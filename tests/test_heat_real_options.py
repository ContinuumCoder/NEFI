"""Heat-solver options for recorded thermography: non-uniform depth cells, Robin coefficients as
differentiable tensors (back and front face), a flash of finite length with a differentiable time
offset, an in-plane amplitude map, the front-face read-out, steps of different sizes and the
depth-line solver. Tiny grids, float64, CPU."""

import math

import pytest
import torch
from torch import nn

from nefi.domain import Domain
from nefi.errors import ConfigError, ShapeError
from nefi.operators.pde import (
    DepthGrid,
    DiffusionStencil,
    ExplicitHeatSimulator,
    FlashPulse,
    GaussianFlash,
    HeatOperator,
    HeatSolveConfig,
    UniformFlash,
    apply_A,
    graded_spacing,
    implicit_euler_frames,
)
from nefi.operators.pde.stencil import BoundarySpec

F64 = torch.float64
SLAB = ((0.0, 2.0), (0.0, 2.0), (0.0, 1.0))


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _rand(shape, seed, lo=0.05, hi=0.25):
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(shape, generator=g, dtype=F64)


def _age_schedule(n_frames: int, dt: float, tau: float, eps: float) -> tuple[int, ...]:
    """Sub-steps per frame interval with steps growing with the age of the heated layer."""
    return tuple(max(1, math.ceil(dt / (eps * ((k + 0.5) * dt + tau)))) for k in range(n_frames))


# ---------------------------------------------------------------------------------------------
# depth grids
# ---------------------------------------------------------------------------------------------
def test_graded_spacing_and_depth_grid_stretching():
    hs = graded_spacing(16, 1.0, first=0.02)
    assert len(hs) == 16 and sum(hs) == pytest.approx(1.0, abs=1e-15)
    assert hs[0] == pytest.approx(0.02, rel=1e-12)
    ratios = [b / a for a, b in zip(hs, hs[1:])]
    assert max(ratios) - min(ratios) < 1e-9 and ratios[0] == pytest.approx(1.1378, abs=1e-4)
    assert graded_spacing(4, 2.0, ratio=1.0) == pytest.approx((0.5,) * 4)
    with pytest.raises(ConfigError):
        graded_spacing(4, 1.0, first=0.1, ratio=1.2)
    # coarse levels keep the stretching: halving the cells merges pairs of cells
    g = DepthGrid.geometric(0.02, 16, 1.0, domain_cells=16)
    fine, coarse = g.faces(16), g.faces(8)
    assert max(abs(a - b) for a, b in zip(coarse, fine[::2])) < 1e-12
    assert g.cells(4) == 4 and DepthGrid.geometric(0.02, 24, 1.0, 16).cells(8) == 12
    table = DepthGrid.from_spacing(hs)
    assert table.spacing(16) == pytest.approx(hs, abs=1e-12)
    assert max(abs(a - b) for a, b in zip(table.faces(8), fine[::2])) < 1e-12
    with pytest.raises(ConfigError):
        DepthGrid(knots=(0.0, 0.6, 0.5, 1.0))


def test_uniform_depth_spacing_reproduces_the_default_solver():
    dom = Domain((5, 4, 6), SLAB)
    a = _rand(dom.shape, 0)
    kw = dict(dt=0.02, n_steps=5, initial=UniformFlash(1.0, 0.1), solver="cg", cg_tol=1e-14,
              cg_max_iter=500, bc=("neumann", "neumann", "robin"), robin_h=0.3)  # fmt: skip
    ref = HeatOperator(dom, **kw).double()
    uni = HeatOperator(dom, depth_spacing=[1.0 / 6] * 6, **kw).double()
    assert uni.solve_config.depth_spacing is not None  # the non-uniform code path
    out = {}
    for name, op in (("ref", ref), ("uni", uni)):
        x = a.clone().requires_grad_(True)
        y = op({"alpha": x})
        (g,) = torch.autograd.grad((y**2).sum(), x)
        out[name] = (y.detach(), g)
    assert torch.allclose(out["uni"][0], out["ref"][0], rtol=1e-11, atol=1e-14)
    assert torch.allclose(out["uni"][1], out["ref"][1], rtol=1e-9, atol=1e-14)


def test_non_uniform_system_is_the_row_scaled_spd_matrix():
    """L = M⁻¹ K: M A is symmetric positive definite, A strictly diagonally dominant, and the
    bilinear form is μᵀ L T."""
    shape, sp, dt = (3, 4, 5), (0.3, 0.25, 0.2), 0.05
    hs = (0.05, 0.1, 0.2, 0.3, 0.35)
    a = _rand(shape, 1)
    st = DiffusionStencil(a, sp, ("neumann", "periodic", "robin"), robin_h=0.7, front_h=0.4,
                          depth_spacing=hs)  # fmt: skip
    n = a.numel()
    eye = torch.eye(n, dtype=F64).reshape(n, *shape)
    A = torch.stack([st.system(dt).apply(e).reshape(-1) for e in eye]).T  # A[i, j]
    m = (torch.tensor(hs, dtype=F64) / (sum(hs) / len(hs))).expand(shape).reshape(-1)
    MA = m[:, None] * A
    assert torch.allclose(MA, MA.T, atol=1e-13)
    assert float(torch.linalg.eigvalsh(MA).min()) > 0
    off = A.abs().sum(1) - A.diagonal().abs()
    assert bool((A.diagonal() - off >= 1.0 - 1e-12).all())
    x, y = torch.randn(shape, dtype=F64), torch.randn(shape, dtype=F64)
    assert abs(float((y * st.apply(x)).sum() - st.bilinear(y, x))) < 1e-10
    # flux continuity across unequal cells: the face conductance is the series value
    g = st.conductances[-1] * (sum(hs) / len(hs))
    a0, a1 = a[..., 0], a[..., 1]
    assert torch.allclose(g[..., 0], 1.0 / (0.5 * hs[0] / a0 + 0.5 * hs[1] / a1))


def test_graded_grid_matches_the_exact_cooling_curve_and_a_fine_grid():
    """Instantaneous flash in an adiabatic plate: T_s = E / √(π α (t + τ)) plus the back-face
    images. Graded cells + front-face read-out + age-proportional steps follow it within 2 %
    (and the 1/√t slope within 0.5 %); 16 uniform cells read out at the front cell miss frame 0
    by 25 %."""
    alpha, tau, dt, n_t = 0.25, 0.004, 0.01, 20
    dom = Domain((1, 1, 16), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
    t = torch.arange(n_t + 1, dtype=F64) * dt
    q = alpha * (t + tau)
    images = sum((2.0 if k else 1.0) * torch.exp(-((2.0 * k) ** 2) / (4.0 * q)) for k in range(5))
    exact = images / torch.sqrt(math.pi * q)

    def frames(**kw):
        op = HeatOperator(dom, dt=dt, n_steps=n_t, obs_frames=range(n_t + 1),
                          initial=FlashPulse(1.0, time_offset=tau),
                          bc=("neumann", "neumann", "neumann"), solver="line", inner_iters=1,
                          **kw).double()  # fmt: skip
        with torch.no_grad():
            return op({"alpha": torch.full(dom.shape, alpha, dtype=F64)})[:, 0, 0]

    sched = _age_schedule(n_t, dt, tau, 0.05)
    graded = frames(depth_grading=0.01, substeps=sched, readout="surface")
    rel = (graded - exact) / exact
    assert float(rel.abs().max()) < 0.02, rel
    assert float(rel[0].abs()) < 1e-12  # frame 0 is the exact layer read at the face
    slope = torch.log(graded[2:-1] / graded[3:]) / torch.log((t[3:] + tau) / (t[2:-1] + tau))
    ex_slope = torch.log(exact[2:-1] / exact[3:]) / torch.log((t[3:] + tau) / (t[2:-1] + tau))
    assert float((slope - ex_slope).abs().max()) < 0.005
    coarse = frames()  # 16 uniform cells, one step per frame, front-cell read-out
    assert float((coarse[0] - exact[0]) / exact[0]) < -0.2
    # the same steps on 256 uniform cells: the graded grid differs by < 0.5 %
    fine_dom = Domain((1, 1, 16), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
    fine = HeatOperator(fine_dom, dt=dt, n_steps=n_t, obs_frames=range(n_t + 1),
                        initial=FlashPulse(1.0, time_offset=tau), bc="neumann", solver="line",
                        inner_iters=1, depth_cells=256, substeps=sched,
                        readout="surface").double()  # fmt: skip
    with torch.no_grad():
        ref = fine({"alpha": torch.full(fine_dom.shape, alpha, dtype=F64)})[:, 0, 0]
    assert float(((graded - ref) / ref).abs().max()) < 0.005


def test_graded_grid_with_a_buried_defect_matches_a_fine_grid():
    """A 1:20 insulating block under part of the face: 16 graded solver cells against 64 uniform
    solver cells nested in the field's cells (exact piecewise-constant α)."""
    dom = Domain((6, 6, 8), ((0.0, 3.0), (0.0, 3.0), (0.0, 1.0)))
    a = torch.full(dom.shape, 0.2, dtype=F64)
    a[1:4, 2:5, 3:5] = 0.01
    kw = dict(dt=0.02, n_steps=15, obs_frames=(0, 1, 2, 4, 8, 15),
              initial=FlashPulse(1.0, time_offset=0.01), bc=("neumann", "neumann", "robin"),
              robin_h=0.05, solver="line", inner_iters=6, substeps=4,
              readout="surface")  # fmt: skip
    fine = HeatOperator(dom, depth_cells=64, **kw).double()
    graded = HeatOperator(dom, depth_grading=0.02, depth_cells=16, **kw).double()
    assert torch.allclose(fine.solver_alpha(a)[..., ::8], a)  # nested cells: exact α
    with torch.no_grad():
        yf, yg = fine({"alpha": a}), graded({"alpha": a})
    rel = float(((yg - yf) / yf).abs().max())
    assert rel < 0.01, rel  # 0.65 % (the harmonic overlap average: 2.8 %)
    # the defect signal (over the defect minus the sound mean) agrees to 5 %
    sig_f = yf[-1, 1:4, 2:5].mean() - yf[-1, 4:, :2].mean()
    sig_g = yg[-1, 1:4, 2:5].mean() - yg[-1, 4:, :2].mean()
    assert float(sig_f) > 0 and abs(float(sig_g / sig_f) - 1.0) < 0.05


def test_inner_solvers_agree_on_graded_cells():
    dom = Domain((6, 5, 8), SLAB)
    a = _rand(dom.shape, 2)
    kw = dict(dt=0.02, n_steps=6, initial=UniformFlash(1.0, 0.1), robin_h=0.3,
              bc=("neumann", "neumann", "robin"), depth_grading=0.03, depth_cells=10)  # fmt: skip
    ref = HeatOperator(dom, solver="cg", cg_tol=1e-14, cg_max_iter=500, **kw).double()
    with torch.no_grad():
        y0 = ref({"alpha": a})
        for solver, k, tol in (
            ("jacobi", 400, 1e-12),
            ("chebyshev", 120, 1e-12),
            ("line", 10, 1e-9),
        ):
            y = HeatOperator(dom, solver=solver, inner_iters=k, **kw).double()({"alpha": a})
            assert float((y - y0).abs().max() / y0.abs().max()) < tol, solver


# ---------------------------------------------------------------------------------------------
# gradients
# ---------------------------------------------------------------------------------------------
def _real_options_op(**kw):
    dom = Domain((3, 2, 4), ((0.0, 1.0), (0.0, 1.0), (0.0, 0.5)))
    base = dict(dt=0.02, n_steps=4, initial=FlashPulse(1.0, time_offset=0.01, duration=0.003,
                alpha=0.15), bc=("neumann", "neumann", "robin"), solver="cg", cg_tol=1e-14,
                cg_max_iter=500, depth_grading=0.04, depth_cells=5, readout="surface")  # fmt: skip
    base.update(kw)
    return HeatOperator(dom, **base).double()


def test_adjoint_gradients_of_boundary_coefficients_timing_and_amplitude():
    """Adjoint (fused and per step) and checkpoint gradients w.r.t. α, the back / front Robin
    coefficients, the flash time offset and the amplitude map equal unrolled autograd, also with
    steps of different sizes."""
    a = _rand((3, 2, 4), 3)
    w = torch.randn(4, 3, 2, generator=torch.Generator().manual_seed(4), dtype=F64)
    inputs = (
        a,
        torch.tensor(0.8, dtype=F64),
        torch.tensor(0.3, dtype=F64),
        torch.tensor(0.012, dtype=F64),
        1.0 + 0.1 * _rand((3, 2), 5),
    )
    for substeps in (1, (3, 2, 1)):
        grads = {}
        for mode, assembly in (("autograd", "fused"), ("adjoint", "fused"),
                               ("adjoint", "per_step"), ("checkpoint", "fused")):  # fmt: skip
            op = _real_options_op(grad_mode=mode, adjoint_assembly=assembly, substeps=substeps)
            xs = [x.clone().requires_grad_(True) for x in inputs]
            y = op({"alpha": xs[0]}, robin_h=xs[1], front_h=xs[2], time_offset=xs[3],
                   amplitude=xs[4])  # fmt: skip
            loss = (w * y).sum() + 0.5 * (y**2).sum()
            grads[(mode, assembly)] = torch.autograd.grad(loss, xs)
        ref = grads[("autograd", "fused")]
        assert all(float(g.abs().max()) > 0 for g in ref)
        for key, gs in grads.items():
            for g, r in zip(gs, ref):
                assert float((g - r).abs().max() / r.abs().max()) < 1e-8, (substeps, key)


def test_gradcheck_boundary_coefficients_and_time_offset():
    op = _real_options_op(substeps=(2, 1))
    a = _rand((3, 2, 4), 6).requires_grad_(True)
    hb = torch.tensor(0.8, dtype=F64, requires_grad=True)
    hf = torch.tensor(0.3, dtype=F64, requires_grad=True)
    tau = torch.tensor(0.012, dtype=F64, requires_grad=True)

    def fn(a_, hb_, hf_, tau_):
        return op({"alpha": a_}, robin_h=hb_, front_h=hf_, time_offset=tau_)

    assert torch.autograd.gradcheck(fn, (a, hb, hf, tau), eps=1e-7, atol=1e-6, rtol=1e-5)


def test_trainable_coefficients_as_parameters_are_shared_across_resolutions():
    dom = Domain((4, 4, 4), SLAB)
    h = nn.Parameter(torch.tensor(0.5, dtype=F64))
    op = HeatOperator(dom, dt=0.05, n_steps=3, initial=UniformFlash(1.0, 0.2), robin_h=h,
                      bc=("neumann", "neumann", "robin"), solver="cg", cg_tol=1e-13,
                      depth_grading=0.1).double()  # fmt: skip
    assert any(p is h for p in op.parameters())
    coarse = op.at_resolution((2, 2, 2))
    assert coarse.robin_h_tensor is h
    assert coarse.solve_config.depth_spacing[0] == pytest.approx(
        op.solve_config.depth_spacing[0] + op.solve_config.depth_spacing[1]
    )
    (coarse({"alpha": torch.full((2, 2, 2), 0.15, dtype=F64)}) ** 2).sum().backward()
    assert h.grad is not None and float(h.grad) < 0  # a loss coefficient cools the face


# ---------------------------------------------------------------------------------------------
# flash and read-out
# ---------------------------------------------------------------------------------------------
def test_flash_pulse_energy_limits_and_equivalent_layer():
    edges = [k / 256 for k in range(257)]
    for d in (0.0, 0.002, 0.009, 0.01):
        lay = FlashPulse(2.5, time_offset=0.01, duration=d, alpha=0.15).layer(edges)
        assert float((lay / 256).sum()) == pytest.approx(2.5, rel=1e-10), d
        assert bool((lay[1:] <= lay[:-1] + 1e-12 * lay.max()).all())  # decreasing with depth
    # instantaneous: the Gaussian layer of width √(2 α τ); width_z gives the same layer
    dom = Domain((2, 2, 64), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
    w = math.sqrt(2 * 0.15 * 0.01)
    gauss = UniformFlash(math.sqrt(2 / math.pi) / w, w)(dom)
    assert torch.allclose(FlashPulse(1.0, time_offset=0.01, alpha=0.15)(dom), gauss, atol=1e-12)
    assert torch.allclose(FlashPulse(1.0, width_z=w)(dom), gauss, atol=1e-12)
    # a short pulse is the instantaneous flash duration / 2 later
    short = FlashPulse(1.0, time_offset=0.01, duration=2e-5, alpha=0.15)(dom)
    mid = FlashPulse(1.0, time_offset=0.01 - 1e-5, alpha=0.15)(dom)
    assert float((short - mid).abs().max() / mid.max()) < 1e-5
    # graded cells: exact cell averages, same heat on every grid
    hs = graded_spacing(10, 1.0, first=0.01)
    e = [0.0]
    for h in hs:
        e.append(e[-1] + h)
    lay = FlashPulse(1.0, time_offset=0.01, alpha=0.15).layer(e)
    assert float((lay * torch.tensor(hs, dtype=F64)).sum()) == pytest.approx(1.0, rel=1e-10)
    # per-pixel diffusivity and differentiable timing
    al = torch.tensor([[0.1, 0.2]], dtype=F64)
    tau = torch.tensor(0.01, dtype=F64, requires_grad=True)
    lay = FlashPulse(1.0, duration=0.004).layer(edges, alpha=al, time_offset=tau)
    assert lay.shape == (1, 2, 256)
    (g,) = torch.autograd.grad(lay[..., 0].sum(), tau)
    assert float(g) < 0  # an older layer is cooler at the face
    with pytest.raises(ConfigError):
        FlashPulse(1.0, time_offset=0.01, duration=0.02)
    with pytest.raises(ConfigError):
        FlashPulse(1.0, time_offset=0.01, width_z=0.05)
    with pytest.raises(ConfigError):
        FlashPulse(1.0, time_offset=0.01)(dom)  # needs a diffusivity (or the operator's)
    # through the operator: the field's front cells give the diffusivity
    op = HeatOperator(dom, n_steps=2, initial=FlashPulse(1.0, time_offset=0.01), bc="neumann")
    with pytest.raises(ConfigError):
        op.initial_state()
    T0 = op.initial_state(alpha=torch.full(dom.shape, 0.15, dtype=F64))
    assert torch.allclose(T0, FlashPulse(1.0, time_offset=0.01, alpha=0.15)(dom), atol=1e-12)
    T1 = op.initial_state(alpha=torch.full(dom.shape, 0.15, dtype=F64), time_offset=0.02)
    assert float(T1[..., 0].mean()) < float(T0[..., 0].mean())


def test_surface_readout_ratio_and_limits():
    """The read-out ratio is the face value over the front-cell average of the Gaussian layer of
    width √(w0² + 2 α t): ≈ 1 + h0²/(6 w²) for thin cells, exact frame 0 on any grid."""
    w0, alpha = 0.04, 0.2
    times = torch.tensor([0.0, 0.01, 0.1], dtype=F64)
    for h0 in (0.0625, 0.02, 0.002):
        r = UniformFlash(1.0, w0).surface_ratio(h0, times, torch.tensor(alpha, dtype=F64))
        z = torch.linspace(0.0, h0, 20001, dtype=F64)
        for k, t in enumerate(times):
            wt = math.sqrt(w0**2 + 2 * alpha * float(t))
            prof = torch.exp(-(z**2) / (2 * wt**2))
            avg = float(torch.trapezoid(prof, z)) / h0
            assert float(r[k]) == pytest.approx(1.0 / avg, rel=1e-6)
        assert float(r[0]) == pytest.approx(1.0 + h0**2 / (6 * w0**2), rel=0.1 * h0 / w0 + 1e-4)
    assert float(UniformFlash(1.0, w0).surface_ratio(1e-4, times, alpha).max()) < 1.0 + 1e-5
    # frame 0 through the operator: the layer's face value, on a coarse and on a fine grid
    for nz, kw in ((4, {}), (16, {"depth_grading": 0.005})):
        dom = Domain((2, 2, nz), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
        op = HeatOperator(dom, dt=0.01, n_steps=2, obs_frames=(0, 2), solver="cg",
                          initial=FlashPulse(1.0, time_offset=0.004, alpha=0.2), bc="neumann",
                          readout="surface", **kw).double()  # fmt: skip
        with torch.no_grad():
            y = op({"alpha": torch.full(dom.shape, 0.2, dtype=F64)})
        assert float(y[0].mean()) == pytest.approx(1.0 / math.sqrt(math.pi * 0.2 * 0.004), rel=1e-9)
    with pytest.raises(ConfigError):
        HeatOperator(dom, n_steps=2, initial=torch.ones(dom.shape), readout="surface")(
            {"alpha": torch.full(dom.shape, 0.2)}
        )


def test_amplitude_map_and_call_argument_validation():
    dom = Domain((4, 3, 4), SLAB)
    a = _rand(dom.shape, 13)
    kw = dict(dt=0.05, n_steps=3, obs_frames=(0, 3), solver="cg", cg_tol=1e-13,
              bc=("neumann", "neumann", "neumann"))  # fmt: skip
    ic = UniformFlash(1.0, 0.2)
    op = HeatOperator(dom, initial=ic, **kw).double()
    amp = 1.0 + 0.2 * _rand((4, 3), 7)
    # the map multiplies the initial temperature (and so frame 0), then the heat spreads
    direct = HeatOperator(dom, initial=ic(dom) * amp[..., None], **kw).double()
    with torch.no_grad():
        y, y_direct = op({"alpha": a}, amplitude=amp), direct({"alpha": a})
    assert torch.allclose(y, y_direct, rtol=1e-12)
    assert torch.allclose(y[0], op({"alpha": a})[0] * amp, rtol=1e-12)
    coarse = op.at_resolution((2, 3, 4))  # a default map follows the lateral resolution
    op_amp = HeatOperator(dom, initial=ic, amplitude=amp, **kw).double()
    assert torch.allclose(op_amp({"alpha": a}), y, rtol=1e-12)
    assert op_amp.at_resolution((2, 3, 2))(
        {"alpha": torch.full((2, 3, 2), 0.1, dtype=F64)}
    ).shape == (2, 2, 3)
    assert coarse.amplitude is None
    with pytest.raises(ShapeError):
        op({"alpha": a}, amplitude=torch.ones(5, 3))
    with pytest.raises(ConfigError):  # the back face is not 'robin'
        op({"alpha": a}, robin_h=torch.tensor(0.1))
    with pytest.raises(ConfigError):  # time_offset needs a FlashPulse
        op({"alpha": a}, time_offset=0.01)
    with pytest.raises(ConfigError):
        HeatOperator(Domain((4, 4), ((0, 1), (0, 1))), bc="periodic", front_h=0.1)
    with pytest.raises(ConfigError):
        HeatOperator(dom, depth_spacing=[0.5, 0.6])  # does not fill the slab's depth
    with pytest.raises(ConfigError):
        HeatOperator(dom, bc="periodic", depth_grading=0.1)
    assert HeatOperator(dom, depth_spacing=[0.25, 0.75]).solver_shape == (4, 3, 2)


def test_front_face_loss_cools_and_matches_the_explicit_simulator():
    dom = Domain((4, 4, 6), SLAB)
    a = _rand(dom.shape, 8)
    ic = UniformFlash(1.0, 0.2)
    sim = ExplicitHeatSimulator(dom, dt=0.05, n_steps=10, initial=ic, front_h=0.5,
                                bc=("neumann", "neumann", "neumann"))  # fmt: skip
    fe = sim({"alpha": a})
    errs = []
    for m in (1, 4, 16):
        op = HeatOperator(dom, dt=0.05, n_steps=10, initial=ic, front_h=0.5, substeps=m,
                          bc=("neumann", "neumann", "neumann"), solver="cg",
                          cg_tol=1e-13).double()  # fmt: skip
        errs.append(float((op({"alpha": a}) - fe).abs().max() / fe.abs().max()))
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.02, errs
    op = HeatOperator(dom, dt=0.05, n_steps=10, initial=ic, front_h=0.5, solver="cg",
                      cg_tol=1e-13, bc=("neumann", "neumann", "neumann")).double()  # fmt: skip
    out = op.simulate(a, return_states=True)
    heat = torch.cat([out["T0"].sum().view(1), out["states"].sum(dim=(1, 2, 3))])
    assert bool((torch.diff(heat) < 0).all())
    # the same coefficient as a call argument gives the same frames
    op0 = HeatOperator(dom, dt=0.05, n_steps=10, initial=ic, solver="cg", cg_tol=1e-13,
                       bc=("neumann", "neumann", "neumann")).double()  # fmt: skip
    with torch.no_grad():
        assert torch.allclose(op0({"alpha": a}, front_h=0.5), op({"alpha": a}), rtol=1e-11)
    assert BoundarySpec.parse(None, 3, front_h=0.2).has_front
    with pytest.raises(ConfigError):
        BoundarySpec(("periodic", "periodic", "periodic"), front_h=0.1)


def test_steps_of_different_sizes():
    dom = Domain((4, 4, 5), SLAB)
    a = _rand(dom.shape, 9)
    kw = dict(dt=0.05, n_steps=4, obs_frames=(0, 1, 3, 4), initial=UniformFlash(1.0, 0.2),
              solver="cg", cg_tol=1e-14, cg_max_iter=500)  # fmt: skip
    with torch.no_grad():
        same = HeatOperator(dom, substeps=(3, 3), **kw).double()
        assert same.substeps == 3
        assert torch.equal(
            same({"alpha": a}), HeatOperator(dom, substeps=3, **kw).double()({"alpha": a})
        )
        var = HeatOperator(dom, substeps=(8, 4, 2), **kw).double()
        assert var.substeps == (8, 4, 2, 2) and var.solve_config.n_steps == 16
        assert var.solve_config.obs_steps == (0, 8, 14, 16)
        fine = HeatOperator(dom, substeps=8, **kw).double()({"alpha": a})
        coarse = HeatOperator(dom, substeps=2, **kw).double()({"alpha": a})
        y = var({"alpha": a})
        assert float((y - fine).abs().max()) < float((coarse - fine).abs().max())
        st = var.simulate(a, return_states=True)["states"]
        assert st.shape == (4, *dom.shape)
        assert torch.allclose(st[-1][..., 0], y[-1], rtol=1e-12)
    cfg = HeatSolveConfig((0.5, 0.5, 0.2), 0.1, 3, (1, 3), BoundarySpec.parse(None, 3),
                          step_dt=(0.1, 0.05, 0.05))  # fmt: skip
    assert cfg.step(1) == 0.1 and cfg.step(3) == 0.05
    with pytest.raises(ConfigError):
        HeatSolveConfig((0.5, 0.5, 0.2), 0.1, 3, (1,), BoundarySpec.parse(None, 3), step_dt=(0.1,))
    with pytest.raises(ConfigError):
        HeatOperator(dom, n_steps=2, substeps=(2, 2, 2))


def test_line_solver_converges_to_the_implicit_solution():
    dom = Domain((8, 8, 6), ((0.0, 8.0), (0.0, 8.0), (0.0, 1.0)))
    a = _rand(dom.shape, 10, 0.01, 0.25)
    b = torch.rand(dom.shape, generator=torch.Generator().manual_seed(11), dtype=F64)
    bc, hs = ("neumann", "neumann", "robin"), graded_spacing(6, 1.0, first=0.05)
    sys_ = DiffusionStencil(a, dom.spacing(), bc, robin_h=0.2, depth_spacing=hs).system(0.05)
    unit = torch.eye(a.numel(), dtype=F64).reshape(-1, *dom.shape)
    A = torch.stack([sys_.apply(e).reshape(-1) for e in unit]).T
    ref = torch.linalg.solve(A, b.reshape(-1)).reshape(dom.shape)
    errs = [float((sys_.line_sweeps(b, b, k) - ref).norm() / ref.norm()) for k in (1, 2, 4)]
    assert errs[0] < 0.1 and errs[2] < 1e-4 and errs[0] > errs[1] > errs[2], errs
    # the functional form gives the same matrix
    x = torch.randn(dom.shape, dtype=F64)
    y = apply_A(x, a, 0.05, dom.spacing(), bc, robin_h=0.2, depth_spacing=hs)
    assert torch.allclose(y, sys_.apply(x))
    # the Thomas-recursion inverse of the depth blocks (used for large blocks on CUDA)
    from nefi.operators.pde.stencil import _tridiagonal_inverse

    g = torch.Generator().manual_seed(14)
    up, dn = -torch.rand(5, 24, generator=g, dtype=F64), -torch.rand(5, 24, generator=g, dtype=F64)
    up[:, -1], dn[:, 0] = 0.0, 0.0
    d = 1.0 + up.abs() + dn.abs() + torch.rand(5, 24, generator=g, dtype=F64)
    B = torch.diag_embed(d) + torch.diag_embed(up[:, :-1], 1) + torch.diag_embed(dn[:, 1:], -1)
    assert torch.allclose(_tridiagonal_inverse(d, up, dn), torch.linalg.inv(B), atol=1e-12)


def test_thermal_instance_exposes_the_options_and_keeps_its_defaults():
    from nefi.instances.thermal_tomography import ThermalTomography
    from nefi.instances.thermal_tomography.realdata import PhysicalScales, pvc_overrides

    ref = ThermalTomography(preset="smoke").operator()
    assert ref.solve_config.depth_spacing is None and ref.readout == "cell"
    assert ref.bc.front_h == 0.0 and isinstance(ref.initial, GaussianFlash)
    inst = ThermalTomography(
        preset="smoke", initial="pulse", flash_time_offset=0.02, bc_lateral="neumann",
        bc_back="robin", robin_h=0.05, front_h=0.02, depth_grading=0.03,
        implicit_substeps=(4, 2, 1), solver="line", jacobi_iters=2, readout="surface",
    )  # fmt: skip
    op = inst.operator()
    assert op.solve_config.depth_spacing[0] == pytest.approx(0.03)
    assert op.substeps == (4, 2) + (1,) * 28 and isinstance(op.initial, FlashPulse)
    gt, meas = inst.make_measurement(0)  # explicit simulator with the front-face loss
    with torch.no_grad():
        y = op({"alpha": gt["alpha"].float()})
    assert y.shape == meas.data.shape
    assert float(((y - meas.data) ** 2).mean().sqrt() / meas.data.abs().max()) < 0.05
    scales = PhysicalScales(alpha_phys=1.2e-7, L0=0.005, thickness=0.005, t_total=36.0)
    over = pvc_overrides(scales, robin_h=0.036, front_h=0.005, depth_grading_m=1e-4,
                         readout="surface")  # fmt: skip
    assert over["depth_grading"] == pytest.approx(0.02) and over["front_h"] == 0.005


def test_multiscale_inversion_runs_on_graded_cells():
    """A two-stage curriculum rebuilds the operator at the coarse grid with the same stretching
    (half the depth cells) and inverts end to end."""
    from nefi.instances.thermal_tomography import ThermalTomography

    inst = ThermalTomography(
        preset="smoke", n_stages=2, stage_steps=(3, 3), steps=6, depth_grading=0.05,
        initial="pulse", flash_time_offset=0.02, readout="surface", solver="line",
        jacobi_iters=2, bc_lateral="neumann",
    )  # fmt: skip
    op = inst.operator()
    coarse = op.at_resolution((8, 8, 3))
    assert coarse.solver_shape == (8, 8, 3) and op.solver_shape == (16, 16, 6)
    assert coarse.solve_config.depth_spacing[0] == pytest.approx(
        sum(op.solve_config.depth_spacing[:2])
    )
    out = inst.run(seed=0, device="cpu")
    assert math.isfinite(out.metrics["mse"]) and math.isfinite(out.metrics["surface_psnr"])


def test_implicit_euler_frames_accepts_tensor_coefficients_in_every_mode():
    dom = Domain((3, 3, 4), SLAB)
    cfg = HeatSolveConfig(dom.spacing(), 0.05, 3, (1, 3), BoundarySpec.parse("robin", 3),
                          solver="cg", cg_tol=1e-14, cg_max_iter=300)  # fmt: skip
    a = _rand(dom.shape, 12)
    T0 = GaussianFlash(1.0, 0.8, 0.2)(dom).to(F64)
    out = {}
    for mode in ("autograd", "adjoint", "checkpoint"):
        h = torch.tensor(0.6, dtype=F64, requires_grad=True)
        y = implicit_euler_frames(a, T0, cfg, mode, robin_h=h)
        (g,) = torch.autograd.grad(y.sum(), h)
        out[mode] = float(g)
    assert out["adjoint"] == pytest.approx(out["autograd"], rel=1e-9)
    assert out["checkpoint"] == pytest.approx(out["autograd"], rel=1e-9)
