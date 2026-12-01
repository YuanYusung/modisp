"""Independent displacement, traction, mass, and mode-shape checks."""
import os

import numpy as np
from scipy.integrate import quad, trapezoid
from scipy.optimize import brentq

import modisp as md


def fields(model, periods, phase, depths=(), wave=0, identify=True):
    backend = os.environ.get("MODISP_TEST_BACKEND", "cpu")
    native = md._cpu if backend == "cpu" else md._load_cuda()
    return native.eigenfunctions(
        *(v[None] for v in np.asarray(model, dtype=float).T),
        np.asarray(periods), np.asarray(phase, dtype=float)[None], np.asarray(depths),
        wave, identify, 0, 64 * 1024**2,
    )


def test_love_layer_analytic_shapes_mass_nodes_and_overlap():
    model = [[1., 3., 1.5, 2.], [0., 6., 3.5, 2.7]]
    periods = [.3, .31]
    z = np.array([0., .007, .12, .9, 1., 1.04, 2.1])
    profiles, roots = [], []
    for t in periods:
        w = 2*np.pi/t

        def equation(c):
            q = w*np.sqrt(1/1.5**2 - 1/c**2)
            b = w*np.sqrt(1/c**2 - 1/3.5**2)
            return 2.7*3.5**2*b*np.cos(q) - 2*1.5**2*q*np.sin(q)

        grid = np.linspace(1.5, 3.5, 1025)
        brackets = np.flatnonzero(np.diff(np.signbit(equation(grid))))[:3]
        c = np.array([brentq(equation, grid[i], grid[i+1], xtol=2e-14) for i in brackets])
        q, b = w*np.sqrt(1/1.5**2 - 1/c**2), w*np.sqrt(1/c**2 - 1/3.5**2)
        mass = 2*(.5 + np.sin(2*q)/(4*q)) + 2.7*np.cos(q)**2/(2*b)
        roots.append(c)
        profiles.append(list(zip(q, b, np.sqrt(mass))))
    roots = np.asarray(roots).T
    result = fields(model, periods, roots, z, wave=1)
    assert not result["flags"].any()
    np.testing.assert_array_equal(result["order"][0], [[0, 0], [1, 1], [2, 2]])
    for f, params in enumerate(profiles):
        for mode, (q, b, scale) in enumerate(params):
            u = np.where(z < 1, np.cos(q*z), np.cos(q)*np.exp(-b*(z-1)))/scale
            tau = np.where(z < 1, -2*1.5**2*q*np.sin(q*z), -2.7*3.5**2*b*np.cos(q)*np.exp(-b*(z-1)))/scale
            sign = np.sign(result["ut"][0, mode, f, 0])
            np.testing.assert_allclose(sign*result["ut"][0, mode, f], u, atol=4e-10)
            np.testing.assert_allclose(sign*result["tt"][0, mode, f], tau, atol=3e-8)
    for i, (q, b, s) in enumerate(profiles[0]):
        for j, (r, a, n) in enumerate(profiles[1]):
            inner = 2*quad(lambda x: np.cos(q*x)*np.cos(r*x), 0, 1)[0]
            inner += 2.7*np.cos(q)*np.cos(r)/(b+a)
            np.testing.assert_allclose(result["overlap"][0, 0, i, j], (inner/(s*n))**2, atol=5e-11)
    # A water column carries zero SH displacement and energy.
    wet_model = [[.4, 1.5, 0., 1.02], *model]
    wet = fields(wet_model, periods, roots, np.r_[.05, z+.4], wave=1)
    np.testing.assert_array_equal(wet["ut"][..., 0], 0.)
    np.testing.assert_array_equal(wet["tt"][..., 0], 0.)
    np.testing.assert_allclose(wet["ut"][..., 1:], result["ut"], atol=2e-12)


def test_rayleigh_halfspace_analytic_components_and_tail():
    alpha, beta, density = 6., 3.5, 2.7
    ratio = (beta/alpha)**2
    x = brentq(lambda x: ((x-8)*x+24-16*ratio)*x-16*(1-ratio), .6, .99)
    c = beta*np.sqrt(x)
    model = [[0., alpha, beta, density]]
    depths = np.r_[0., np.geomspace(.001, 100., 44)]
    out = fields(model, [1.], [[c]], depths)
    assert out["flags"].item() == 0 and out["order"].item() == 0
    w, mu = 2*np.pi, density*beta**2
    k = w/c
    p, s = np.sqrt(k**2-(w/alpha)**2), np.sqrt(k**2-(w/beta)**2)
    a = 2*mu*k-density*w*w/k
    sv = -2*mu*p/a
    # Independent half-space potentials, with shear traction zero at z=0.
    pvec = np.array([1., -p/k, -2*mu*p, a])
    svec = sv*np.array([s/k, -1., -a, 2*mu*s])
    mass = density*(pvec[:2]@pvec[:2]/(2*p) + svec[:2]@svec[:2]/(2*s) +
                    2*(pvec[:2]@svec[:2])/(p+s))
    expected = (pvec[:, None]*np.exp(-p*depths)+svec[:, None]*np.exp(-s*depths))/np.sqrt(mass)
    sign = np.sign(out["uz"].flat[0]*expected[1, 0])
    for idx, component in enumerate(("ur", "uz", "tr", "tz")):
        np.testing.assert_allclose(sign*out[component][0, 0, 0], expected[idx], atol=3e-10)


def test_wet_rayleigh_acoustics_interface_and_missing_roots():
    model = [[.4, 1.5, 0., 1.02], [0., 6., 3.5, 2.7]]
    c = np.array([1.651904832229830, 3.230686544320876])
    depths = np.array([0., .172, .4-1e-10, .4, .75])
    out = fields(model, [.5], np.r_[c, np.nan, 3.5][:, None], depths)
    np.testing.assert_array_equal(out["flags"].ravel(), [0, 0, 1, 2])
    np.testing.assert_array_equal(out["order"].ravel(), [0, 1, -1, -1])
    u, w, tau, sigma = (out[k][0, :2, 0] for k in ("ur", "uz", "tr", "tz"))
    omega = 2*np.pi/.5
    k = omega/c
    q = np.sqrt((omega/1.5)**2-k**2)
    np.testing.assert_allclose(w[:, :3], w[:, :1]*np.cos(q[:, None]*depths[:3]), atol=1e-10)
    np.testing.assert_allclose(sigma[:, :3], -1.02*omega**2/k[:, None]*u[:, :3], atol=1e-11)
    np.testing.assert_allclose(tau[:, :4], 0., atol=1e-8)
    np.testing.assert_allclose(sigma[:, 0], 0., atol=1e-8)
    np.testing.assert_allclose(w[:, 2], w[:, 3], atol=5e-9)
    np.testing.assert_allclose(sigma[:, 2], sigma[:, 3], atol=1e-7)
    assert np.all(abs(u[:, 2]-u[:, 3]) > .1)
    assert np.isnan(out["uz"][0, 2:]).all()


def test_rayleigh_cps_reference_interface_fields_and_padding():
    # QEDispInv ed1b5dd7, sregn96_, flat Earth, T=0.5 s, mode 1. The
    # Fortran routine accepts the material parameters in single precision.
    model = np.array([[1, 3, 1.5, 2], [.8, 3.9, 2.2, 2.4], [0, 6, 3.5, 2.7]], dtype="f4")
    phase = [[1.79697203577464]]
    out = fields(model, [.5], phase)
    reference = [[.348305311696400, .103736363825882, .00734002798731434],
                 [1., -.594568663701853, -.0122768277600966],
                 [0., -40.5208846798505, -3.90519564467230],
                 [0., 43.7710078885673, 4.47023024814196]]
    for key, ref in zip(("ur", "uz", "tr", "tz"), reference):
        np.testing.assert_allclose(out[key].ravel()/out["uz"].flat[0], ref, rtol=1e-6, atol=2e-7)
    padded = fields(np.vstack((model, model[-1])), [.5], phase)
    np.testing.assert_array_equal(padded["order"], [[[1]]])
    for name in ("ur", "uz", "tr", "tz"):
        np.testing.assert_allclose(padded[name][..., :3], out[name], atol=1e-12)
        np.testing.assert_array_equal(padded[name][..., -1], padded[name][..., -2])


def test_deep_trapped_waveguide_and_near_crossing():
    # Herrmann CPS tutorial RDOC, the 54.1015625 Hz low-velocity-zone example.
    model = [[.09, 4, 2.309, 2], [.025, 2, 1, 2], [0, 4, 2.309, 2]]
    speeds = [1.112097914, 1.577176773, 1.897318721, 2.122965625, 2.279119456]
    z = np.linspace(0, .28, 750)
    out = fields(model, [1/54.1015625], np.array(speeds)[:, None], z)
    np.testing.assert_array_equal(out["order"].ravel(), np.arange(5))
    assert not out["flags"].any()
    energy = out["ur"][0, :, 0]**2 + out["uz"][0, :, 0]**2
    # CPS identifies mode 3 as the surface Rayleigh wave at this frequency.
    assert energy[3, 0] > 1e4*max(energy[[0, 1, 2], 0])
    assert np.all((z[np.argmax(energy[[0, 1, 2]], axis=1)] >= .09))
    np.testing.assert_allclose(2*trapezoid(energy, z, axis=-1), 1., atol=4e-4)
    paper = [[.01, 1.55, .18, 1.78], [.01, 1.8, .35, 1.85],
             [.02, 1., .12, 1.5], [0., 2., .6, 1.93]]
    phase = np.repeat([[.17180436959946785], [.17181893982553648]], 2, axis=1)
    out = fields(paper, [1/60.6]*2, phase, [0.])
    assert np.all(out["flags"] == 0)
    matrix = out["overlap"][0, 0]
    np.testing.assert_allclose(np.diag(matrix), 1, atol=4e-11)
    assert matrix[0, 1] < 1e-6
    full = fields(paper, [1/60.6]*2, phase, np.linspace(0, .3, 80))
    np.testing.assert_array_equal(full["overlap"], out["overlap"])
    np.testing.assert_array_equal(full["order"], out["order"])


def test_opaque_love_guide_retains_field_when_order_is_unconfirmed():
    # Even fundamental SH mode of the buried guide. At 80 Hz the solid
    # cap is over 230 decay lengths thick and free-surface corrections to
    # its symmetric-guide eigenvalue lie below binary64 precision.
    model = np.array([[.5, 6., 3.5, 2.7], [.08, 2., 1., 2.], [0., 6., 3.5, 2.7]])
    t = 1./80
    omega = 2*np.pi/t

    def symmetric_guide(c):
        q = omega*np.sqrt(1.-1./c**2)
        b = omega*np.sqrt(1./c**2-1./3.5**2)
        return 2.*q*np.sin(q*.04) - 2.7*3.5**2*b*np.cos(q*.04)

    speed = brentq(symmetric_guide, 1., 1.005, xtol=4e-16)
    result = fields(model, [t], [[speed]], [.0, .54, .58], wave=1)
    assert result["flags"].item() == 0
    assert abs(result["ut"][0,0,0,1]) > 1
    # The independent upward phase winding loses its surface phase in the
    # opaque cap. Keep the usable displacement and withhold absolute order.
    assert result["order"].item() == -1
    backend = os.environ.get("MODISP_TEST_BACKEND", "cpu")
    native = md._cpu if backend == "cpu" else md._load_cuda()
    only = native.eigenfunctions(*(x[None] for x in model.T), [t], [[[speed]]],
                                 np.linspace(0., 1., 300), 1, True, 0, 4000,
                                 emit_fields=False)
    assert set(only) == {"flags", "order", "overlap"}
    np.testing.assert_array_equal(only["order"], result["order"])


def test_period_block_boundary_preserves_branch_identity_and_budget():
    backend = os.environ.get("MODISP_TEST_BACKEND", "cpu")
    model = np.array([[1., 3., 1.5, 2.], [0., 6., 3.5, 2.7]])
    arrays = tuple(np.repeat(x[None], 2, axis=0) for x in model.T)
    # Repeated and reordered samples exercise scattering across chunk seams.
    p = np.geomspace(.18, .48, 83)
    p = p[np.r_[np.arange(82,-1,-2),np.arange(1,82,2),21,40]]
    outputs = []
    sizes = []
    for budget in (64*1024**2, 3*1024**2):
        with md.Solver(backend=backend, accuracy="high", identify_modes=True,
                       threads=1, workspace_bytes=budget, depths=[0., .32]) as solver:
            outputs.append(solver(*arrays, p, nmodes=48, wave="love"))
            stats = solver.stats()
            sizes.append((stats["mode_tracking_blocks"], stats["mode_overlap_workspace_bytes"]))
    large, small = outputs
    assert sizes[0][0] == 2
    assert sizes[1][0] > sizes[0][0]
    assert 0 < sizes[1][1] < min(sizes[0][1], 3*1024**2)
    for name in ("mode_order", "branch_id", "branch_flags", "branch_match_score", "eigenfunction_flags"):
        np.testing.assert_array_equal(getattr(small,name), getattr(large,name))
    for key in large.eigenfunctions:
        np.testing.assert_array_equal(small.eigenfunctions[key], large.eigenfunctions[key])


def test_depth_map_lower_side_repeats_and_compacted_layers():
    model = [[.4, 1.5, 0., 1.02], [0., 4., 2., 2.3], [0., 6., 3.5, 2.7]]
    depths = np.array([0., np.nextafter(.4, 0.), .4, .75])
    indices = [3, 2, 0, 1, 2, 0]
    roots = [[1.651904832229830], [3.230686544320876]]
    ordered = fields(model, [.5], roots, depths)
    permuted = fields(model, [.5], roots, depths[indices])
    assert not ordered["flags"].any()
    for component in ("ur", "uz", "tr", "tz"):
        np.testing.assert_array_equal(permuted[component], ordered[component][..., indices])
    assert np.all(np.abs(ordered["ur"][..., 1] - ordered["ur"][..., 2]) > .1)


def test_reused_solver_recomputes_fields_and_kernels_after_inplace_model_change():
    backend = os.environ.get("MODISP_TEST_BACKEND", "cpu")
    model = np.array([[1., 0.], [3., 6.], [1.5, 3.5], [2., 2.75]])
    options = dict(backend=backend, frequency_strategy="independent", accuracy="high",
                   eigenfunctions=True, phase_kernels="rho", depths=[0., 1.1, 1.1])
    with md.Solver(**options) as solver:
        initial = solver(*model, [.5, .8], nmodes=2)
        # 1.1 km moves from the half-space to the finite layer.
        model[0, 0] = 1.2
        model[3, 0] = 2.2
        changed = solver(*model, [.5, .8], nmodes=2)
    with md.Solver(**options) as fresh:
        expected = fresh(*model, [.5, .8], nmodes=2)
    assert not np.array_equal(initial.eigenfunctions["ur"], changed.eigenfunctions["ur"])
    assert not np.array_equal(initial.phase_kernels["rho"], changed.phase_kernels["rho"])
    np.testing.assert_array_equal(changed.phase_velocity, expected.phase_velocity)
    np.testing.assert_array_equal(changed.eigenfunction_flags, expected.eigenfunction_flags)
    np.testing.assert_array_equal(changed.phase_kernel_flags["rho"], expected.phase_kernel_flags["rho"])
    np.testing.assert_array_equal(changed.phase_kernels["rho"], expected.phase_kernels["rho"])
    for key, values in changed.eigenfunctions.items():
        np.testing.assert_array_equal(values, expected.eigenfunctions[key])
