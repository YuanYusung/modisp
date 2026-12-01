"""Fixed-period, per-layer phase derivatives against independent physics."""
import os

import numpy as np
import pytest
from scipy.optimize import brentq

import modisp as md


BACKEND = os.environ.get("MODISP_TEST_BACKEND", "cpu")
PARAMETERS = ("thickness", "vp", "vs", "rho")
MODEL = np.array([[1., 0.], [3., 6.], [1.5, 3.5], [2., 2.75]])


def solve(model, periods, wave="rayleigh", nmodes=1, kernels=True, **options):
    with md.Solver(backend=BACKEND, accuracy="high", frequency_strategy="independent",
                   phase_kernels=kernels, **options) as solver:
        return solver(*model, periods, nmodes=nmodes, wave=wave)


def test_rayleigh_halfspace_implicit_cubic_and_missing_modes():
    vp, vs = 6., 3.5
    out = solve(([0.], [vp], [vs], [2.7]), [2., 1., 2.], nmodes=2)
    ratio = (vs/vp)**2
    y = brentq(lambda y: ((y-8)*y+24-16*ratio)*y-16*(1-ratio), 0., 1.)
    dy = -16*(1-y)/(3*y*y-16*y+24-16*ratio)
    expected = [0., -vs*dy*ratio/(vp*np.sqrt(y)), np.sqrt(y)+dy*ratio/np.sqrt(y), 0.]
    for name, target in zip(PARAMETERS, expected):
        values = out.phase_kernels[name]
        flags = out.phase_kernel_flags[name]
        assert values.shape == (1, 2, 3, 1) and values.dtype == np.float64
        assert np.all(out.phase_kernel_valid[name][0, 0]) and np.all(flags[0, 0] == 0)
        np.testing.assert_allclose(values[0, 0], target, rtol=1e-5, atol=1e-8)
        np.testing.assert_array_equal(values[:, :, 0], values[:, :, 2])
        assert np.isnan(values[0, 1]).all()
        assert np.all(flags[0, 1] & md.PhaseKernelFlag.MISSING_ROOT)


def love_traction(c, model, omega):
    """Analytical traction at the free surface of a single guiding layer."""
    h, _, vs, density = model
    r = np.sqrt(vs[0]**-2-c**-2)
    s = np.sqrt(c**-2-vs[1]**-2)
    angle = omega*h[0]*r
    return density[1]*vs[1]**2*s*np.cos(angle)-density[0]*vs[0]**2*r*np.sin(angle)


def test_love_layer_and_overtone_against_analytic_traction():
    periods = [.5, 1.]
    out = solve(MODEL, periods, wave="love", nmodes=2)
    for k in range(2):
        for t, period in enumerate(periods):
            omega = 2*np.pi/period
            c0 = out.phase_velocity[0, k, t]
            c = brentq(lambda c: love_traction(c, MODEL, omega), c0-.0001, c0+.0001, xtol=2e-14)
            dc = love_traction(c+1e-22j, MODEL, omega).imag/1e-22
            for i, name in enumerate(PARAMETERS):
                reference = []
                for j in range(2):
                    changed = MODEL.astype(complex)
                    changed[i, j] += 1e-22j
                    reference.append(-love_traction(c, changed, omega).imag/(1e-22*dc))
                np.testing.assert_allclose(out.phase_kernels[name][0, k, t], reference,
                                           rtol=1e-4, atol=1e-6)
                assert np.all(out.phase_kernel_valid[name][0, k, t])
            assert np.all(out.phase_kernels["vp"][0, k, t] == 0.)


def test_wet_rayleigh_against_qed_variational_kernel():
    # QEDispInv ed1b5dd7, flat-earth sregn96_, T=1 s, fundamental;
    # calls use the same FP32-representable material and thickness values.
    # QED water Vs has no perturbation within the acoustic branch.
    model = np.array([[.5, 1., 0.], [1.5, 3., 6.], [0., 1.5, 3.5], [1., 2., 2.75]])
    expected = np.array([[-.110982360497, -.069725523926, 0.],
                         [.160663082699, .060495524698, .000011541603],
                         [np.nan, .627918969026, .001140173094],
                         [-.165333969841, .081695683718, .000706400203]])
    out = solve(model, [1.])
    for i, name in enumerate(PARAMETERS):
        values = out.phase_kernels[name][0, 0, 0]
        np.testing.assert_allclose(values*model[i], expected[i]*model[i], rtol=1e-3, atol=1.25e-5)
    assert out.phase_kernel_flags["vs"][0, 0, 0, 0] & md.PhaseKernelFlag.FIXED_PARAMETER


def test_zero_water_depth_and_one_sided_thickness():
    wet = np.insert(MODEL, 0, [0., 1.5, 0., 1.], axis=1)
    periods = [.5, 1., 2.]
    dry = solve(MODEL, periods)
    same = solve(wet, periods)
    for name in PARAMETERS:
        np.testing.assert_allclose(same.phase_kernels[name][..., 1:], dry.phase_kernels[name],
                                   rtol=1e-5, atol=2e-8)
    # Compare with a right derivative of independently re-solved wet models.
    # All solid interfaces below the water move when the water is thickened.
    h = .0001
    velocity = [same.phase_velocity]
    for step in (h, 2*h):
        changed = wet.copy()
        changed[0, 0] = step
        velocity.append(solve(changed, periods, kernels=False, c_tol_rel=1e-11).phase_velocity)
    origin = solve(wet, periods, kernels=False, c_tol_rel=1e-11).phase_velocity
    right = (-3*origin+4*velocity[1]-velocity[2])/(2*h)
    np.testing.assert_allclose(same.phase_kernels["thickness"][..., 0], right, rtol=5e-4, atol=1e-5)


@pytest.mark.parametrize("wave,water", [("rayleigh", False), ("rayleigh", True), ("love", False)])
def test_independently_resolved_parameter_perturbations(wave, water):
    model = np.insert(MODEL, 0, [.25, 1.5, 0., 1.], axis=1) if water else MODEL
    periods = [.5, .8]
    nominal = solve(model, periods, wave=wave, nmodes=4, c_tol_rel=1e-11)
    speed = nominal.phase_velocity[0, :2]
    assert np.all(np.isfinite(speed))
    # Two guard roots constrain the distance over which the isolated modes may move.
    distances = np.abs(nominal.phase_velocity[0, :, None] - speed[None])
    distances[distances == 0.] = np.nan
    isolation = .25*np.nanmin(distances, axis=0)
    for i, name in enumerate(PARAMETERS):
        for layer, value in enumerate(model[i]):
            if value == 0.:
                continue  # Acoustic Vs is fixed, and half-space thickness is inert.
            changed = []
            step = value*2.e-5
            for direction in (-1., 1.):
                perturbed = model.copy()
                perturbed[i, layer] += direction*step
                field = solve(perturbed, periods, wave=wave, nmodes=4, kernels=False,
                              c_tol_rel=1e-11).phase_velocity[0, :2]
                assert np.all(np.abs(field-speed) < isolation)
                changed.append(field)
            ref = (changed[1]-changed[0])/(2.*step)*value/speed
            calc = nominal.phase_kernels[name][0, :2, :, layer]*value/speed
            np.testing.assert_allclose(calc, ref, atol=1.e-5, rtol=1.e-3)


@pytest.mark.parametrize("wave", ["rayleigh", "love"])
def test_multilayer_density_scale_and_group_identity(wave):
    model = md.CANONICAL_MODELS[5]
    layers = [model.thickness, model.vp, model.vs, model.rho]
    periods = [.7, 1., 2.]
    out = solve(layers, periods, wave=wave, kernels=("thickness", "rho"), group_velocity=True)
    assert set(out.phase_kernels) == {"thickness", "rho"}
    assert np.all(out.phase_kernel_valid["rho"]) and np.all(out.group_velocity_valid)
    c = out.phase_velocity
    np.testing.assert_allclose((out.phase_kernels["rho"]*model.rho).sum(-1)/c,
                               0., rtol=0., atol=2e-6)
    np.testing.assert_allclose((out.phase_kernels["thickness"]*model.thickness).sum(-1)/c,
                               1.-c/out.group_velocity, rtol=5e-4, atol=1e-5)


def test_close_pair_invalid_kernels_leave_phase_intact():
    model = md.CANONICAL_MODELS[3]
    layers = [model.thickness, model.vp, model.vs, model.rho]
    plain = solve(layers, [1.441220], nmodes=6, kernels=False)
    out = solve(layers, [1.441220], nmodes=6, kernels="vs")
    assert plain.phase_kernels is None
    np.testing.assert_array_equal(out.phase_velocity, plain.phase_velocity)
    np.testing.assert_array_equal(out.status, plain.status)
    assert out.close_root_mask.any()
    assert np.all(out.phase_kernel_flags["vs"][out.close_root_mask] & md.PhaseKernelFlag.CLOSE_ROOT)
    assert np.isnan(out.phase_kernels["vs"][out.close_root_mask]).all()
    # Even when the upper member is outside the requested prefix, the lower
    # member's kernel must not silently acquire a valid label.
    truncated = solve(layers, [1.441220], kernels="vs")
    assert np.all(truncated.phase_kernel_flags["vs"] & md.PhaseKernelFlag.CLOSE_ROOT)


@pytest.mark.skipif(BACKEND != "cuda", reason="FP32 phase search requires CUDA")
def test_fp32_phase_with_fp64_kernel_and_repeat_periods():
    periods = [1., .5, 1.]
    single = solve(MODEL, periods, wave="love", precision="float32", kernels="vs")
    double = solve(MODEL, periods, wave="love", precision="float64", kernels="vs")
    plain = solve(MODEL, periods, wave="love", precision="float32", kernels=False)
    np.testing.assert_array_equal(single.phase_velocity, plain.phase_velocity)
    assert single.phase_velocity.dtype == np.float32
    assert single.phase_kernels["vs"].dtype == np.float64
    np.testing.assert_array_equal(single.phase_kernels["vs"][:, :, 0],
                                  single.phase_kernels["vs"][:, :, 2])
    np.testing.assert_allclose(single.phase_kernels["vs"], double.phase_kernels["vs"],
                               rtol=1e-5, atol=1e-7)


def test_love_vp_only_preserves_root_checks_and_structural_zeros():
    wet = np.insert(MODEL, 0, [.25, 1.5, 0., 1.], axis=1)
    reference = solve(wet, [.5], wave="love", nmodes=3, kernels=False)
    c = reference.phase_velocity[0, :, 0]
    # Each model gets one of four original root conditions, including a
    # repeated overtone and a finite root exactly at the search bound.
    roots = np.asarray([[c[0], np.nan], [c[0], c[0]], [c[1], c[2]],
                        [reference.search_bounds[0, 1], np.nan]])[:, :, None]
    models = tuple(np.broadcast_to(layer, (len(roots), len(layer))) for layer in wet)
    bounds = np.repeat(reference.search_bounds, len(roots), axis=0)
    native = md._cpu if BACKEND == "cpu" else md._load_cuda()
    def kernels(ids):
        return native.phase_kernels(*models, np.array([.5]), roots, bounds, 1,
                                    np.array(ids, dtype=np.int32), 2e-5, 0, 1<<20, 1)
    (a, af), (b, bf) = kernels([1]), kernels([1, 2])
    np.testing.assert_array_equal(a[..., 0, :], b[..., 0, :])
    np.testing.assert_array_equal(af[..., 0, :], bf[..., 0, :])
    assert np.any(af == 0) and np.all(a[af == 0] == 0.)
    assert np.isnan(a[af != 0]).all() and np.any(af & md.PhaseKernelFlag.CLOSE_ROOT)
