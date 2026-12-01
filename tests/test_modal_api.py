"""Public modal outputs, matching decisions and CLI archive layout."""
import numpy as np
import pytest

import modisp
from modisp import _modal
from modisp.cli import main


MODEL = np.array([[1.,3.,1.5,2.], [0.,6.,3.5,2.7]])


@pytest.mark.parametrize("options", [{"depths":[0.,-1.]},{"depths":[]},{"eigenfunctions":3},
                                     {"identify_modes":None},{"phase_kernels":("vs","vs")},
                                     {"phase_kernels":"density"}])
def test_modal_option_validation(options):
    with pytest.raises(ValueError):
        modisp.Solver(**options)


def test_new_outputs_restore_periods_and_preserve_phase():
    p = np.geomspace(.31,.36,12)
    options = dict(backend="cpu",nmodes=3,wave="love")
    plain = modisp.dispersion(MODEL,p,**options)
    assert plain.frequency_strategy_used == "anchor_continuation"
    assert plain.eigenfunctions is plain.branch_id is plain.phase_kernels is None
    full = modisp.dispersion(MODEL,p,phase_kernels="vs",depths=[1.,0.,1.,10.],identify_modes=True,**options)
    np.testing.assert_array_equal(plain.phase_velocity,full.phase_velocity)
    idx = np.r_[np.arange(len(p))[::-1],5,5]
    repeat = modisp.dispersion(MODEL,p[idx],phase_kernels="vs",depths=[1.,0.,1.,10.],identify_modes=True,**options)
    for name in ("mode_order","branch_id","branch_flags","branch_match_score","eigenfunction_flags"):
        np.testing.assert_array_equal(getattr(repeat,name),getattr(full,name)[:,:,idx])
    for x,y in ((full.phase_kernels,repeat.phase_kernels),(full.eigenfunctions,repeat.eigenfunctions)):
        for k in x:
            np.testing.assert_array_equal(y[k],x[k][:,:,idx])
    np.testing.assert_array_equal(full.eigenfunctions["ut"][...,0],full.eigenfunctions["ut"][...,2])
    assert (full.mode_order==np.arange(3)[None,:,None]).all()


def test_matching_handles_character_exchange_and_ambiguous_subspace():
    val = np.ones(2,dtype=bool)
    matrix = np.array([[.05,.98],[.99,.04]])
    s,_,ambiguous = _modal._links(matrix,val,val)
    np.testing.assert_array_equal(s,[1,0])
    assert not ambiguous.any()
    uncertain = np.full((2,2),.5)
    def mid(x,m,y):
        return val,np.stack((uncertain,uncertain)),None
    src,score,ambiguous,refined = _modal._trace_links(uncertain,val,val,1.,1.1,mid)
    np.testing.assert_array_equal(src,[-1,-1])
    assert ambiguous.all() and refined.all()


def test_cli_layer_kernels_depths_and_assignments(tmp_path):
    data,out = tmp_path/"in.npz",tmp_path/"out.npz"
    np.savez(data,**dict(zip(("thickness","vp","vs","rho"),MODEL.T)),periods=[.34,.33,.34])
    rc=main(["forward",str(data),"--output",str(out),"--backend","cpu","--wave","love",
             "--nmodes","2","--phase-kernels","vp","thickness","--depths","0",".5","--identify-modes"])
    assert rc==0
    with np.load(out,allow_pickle=False) as z:
        assert z["phase_kernel_vp"].shape == (1,2,3,2)
        assert z["phase_kernel_valid_vp"].all()
        assert (z["phase_kernel_vp"]==0.).all()
        assert "phase_kernel_vs" not in z
        assert z["eigenfunction_ut"].shape == (1,2,3,2)
        np.testing.assert_array_equal(z["branch_id"][:,:,0],z["branch_id"][:,:,2])


def test_individually_repaired_duplicate_keeps_its_own_root_mask():
    from types import SimpleNamespace
    with modisp.Solver(backend="cpu",accuracy="high",phase_kernels="vs",
                       eigenfunctions=True,identify_modes=True) as solver:
        reference=solver(*MODEL.T,[.35],nmodes=3,wave="love")
        # CUDA high FP32 can exhaust the per-trace repair budget between
        # otherwise identical input periods. Simulate a missing lowest root.
        v=reference.phase_velocity.astype(np.float32).repeat(2,axis=2)
        v[0,:,1]=[v[0,1,0],v[0,2,0],np.nan]
        result=SimpleNamespace(phase_velocity=v, period=np.array([.35,.35]),
            search_bounds=reference.search_bounds,backend_used="cpu",wave="love",continuity_flags=None)
        models=tuple(np.ascontiguousarray(a[None,:]) for a in MODEL.T)
        _modal.attach(solver,result,models,modisp._cpu)
        _modal.reconcile_repeated_roots(solver,result,models,modisp._cpu)
    np.testing.assert_array_equal(result.mode_order[0,:,1],[1,2,-1])
    np.testing.assert_array_equal(result.branch_id[0,:2,1],result.branch_id[0,1:,0])
    assert not result.phase_kernel_valid["vs"][0,2,1].any()
    assert np.isnan(result.eigenfunctions["ut"][0,2,1]).all()
