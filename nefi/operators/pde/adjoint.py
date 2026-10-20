"""Implicit-Euler time stepping and its discrete adjoint (NeFTY §4.3, App. D.3).

State equation (NeFTY Eq. 8 / 25), ambient-shifted so it is affine-free::

    F^n = A(α) T^n − T^{n−1} = 0,   A(α) = I − Δt L(α),   n = 1..N_t.

Given a data term ``J = Σ_n ℓ^n(T^n)`` on the observed (surface) frames, the Lagrange multipliers
``μ^n`` of the state residuals satisfy the backward-in-time recurrence (NeFTY Eq. 10 / 26)::

    A(α)ᵀ μ^n = μ^{n+1} + ∂ℓ^n/∂T^n,    μ^{N_t+1} = 0,

solved with the *same* inner solver because ``A`` is symmetric (App. D.2), and the parameter
gradient is assembled as (NeFTY Eq. 11 / 27)::

    dJ/dα = Δt Σ_n (μ^n)ᵀ ∂(L(α) T^n)/∂α,        dJ/dT^0 = μ^1.

Because ``μᵀ L(α) T = −Σ_faces a_f(α) (Δ_f μ)(Δ_f T) − Σ β μ T`` is bilinear, the default
``assembly="fused"`` accumulates the per-face products ``S_f = Σ_n (Δ_f μ^n)(Δ_f T^n)`` during the
backward sweep and differentiates the face conductances ``a_f(α)`` (harmonic mean,
``∂ᾱ/∂α_i = 2α_{i+1}²/(α_i+α_{i+1})²``) **once**; ``assembly="per_step"`` instead runs one small
autograd graph (a VJP of ``α ↦ L(α)T^n``) per step — the literal Eq. (27), kept as a reference.

Robin coefficients given as tensors (back face ``h``, front face ``h_f``) receive
``dJ/dh = −(Δt / h̄) Σ_n Σ_face ν^n T^n`` from the same sweep (the sink ``β = h / Δz`` is linear in
``h``; ``h̄ = Δz`` on a uniform grid). Steps of different sizes (``cfg.step_dt``) use the matrix
``A_n = I − Δt_n L`` of each step in both sweeps and weight step ``n`` by ``Δt_n``.

Non-uniform depth cells (``L = M⁻¹ K``, ``K`` symmetric, ``M = diag(h_k / h̄)``): ``Aᵀ = M A M⁻¹``,
so the recurrence is solved for ``ν^n = M⁻¹ μ^n`` with the forward matrix,
``A ν^n = ν^{n+1} + M⁻¹ ∂ℓ^n/∂T^n``; the gradient is ``dJ/dα = Δt Σ_n (ν^n)ᵀ ∂(K(α) T^n)/∂α``
(the face products of ``ν`` against the conductances of ``K``) and ``dJ/dT^0 = M ν^1``.

Memory: the forward stores the detached trajectory ``T^1..T^{N_t}`` (``O(N_g N_t)``); the
backward keeps ``O(N_g)`` work arrays. Unlike back-propagation through the unrolled solver
(``grad_mode="autograd"``, ``O(K N_g N_t)``), nothing from the ``K`` inner iterations is kept.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch.autograd.function import once_differentiable

from ...errors import ConfigError
from ...utils.compat import cudagraph_mark_step_begin
from .linear_solvers import conjugate_gradient
from .stencil import (
    STENCIL_BACKENDS,
    BoundarySpec,
    DiffusionStencil,
    ImplicitSystem,
    _chebyshev_sweeps_roll,
    _jacobi_sweeps_roll,
    _use_flat,
    check_depth_spacing,
    face_conductances,
)

SOLVERS = ("jacobi", "chebyshev", "cg", "line")
GRAD_MODES = ("adjoint", "autograd", "checkpoint")
ASSEMBLY_MODES = ("fused", "per_step")

__all__ = [
    "ASSEMBLY_MODES",
    "GRAD_MODES",
    "SOLVERS",
    "HeatSolveConfig",
    "ImplicitEulerAdjoint",
    "StepSystems",
    "implicit_euler_frames",
    "rollout",
    "solve_step",
    "surface",
]


@dataclass(frozen=True)
class HeatSolveConfig:
    """Static description of an implicit-Euler heat solve (hashable, no tensors).

    Args:
        spacing: physical cell size per grid axis (last axis = through-thickness z; with
            ``depth_spacing`` its last entry is the mean depth cell).
        dt: time step ``Δt`` (NeFTY Tab. 5: 0.05, aligned with the camera frame rate).
        n_steps: number of implicit-Euler steps ``N_t`` (Tab. 5: 100).
        obs_steps: sorted step indices whose front surface is observed; ``0`` is the initial
            state, ``n ≥ 1`` the state after ``n`` steps.
        bc: boundary conditions.
        face_mode: ``"harmonic"`` (Prop. 1) or ``"arithmetic"``.
        solver: inner linear solver, ``"jacobi"`` (Eq. 24), ``"chebyshev"`` (Chebyshev-accelerated
            Jacobi, :meth:`~nefi.operators.pde.stencil.ImplicitSystem.chebyshev_sweeps`: the same
            accuracy with ≈ 2.5× fewer iterations at the Tab. 5 time step), ``"cg"`` or ``"line"``
            (block Jacobi with exact depth-line solves,
            :meth:`~nefi.operators.pde.stencil.ImplicitSystem.line_sweeps`: for cells much thinner
            than wide, e.g. graded depth cells of a plate).
        inner_iters: Jacobi sweeps / Chebyshev / line iterations ``K`` per step (Tab. 5: 50
            Jacobi).
        cg_tol / cg_max_iter / cg_precond: CG relative tolerance, iteration cap and Jacobi
            preconditioning.
        assembly: adjoint gradient assembly, ``"fused"`` (default) or ``"per_step"``.
        compile: run the ``K`` Jacobi sweeps of every gradient-free solve (the adjoint's forward
            and backward sweeps) through ``torch.compile`` (opt-in; one-time compile cost of tens of
            seconds, then several-fold fewer kernel launches — the setting for CUDA servers).
        compile_mode: ``mode`` passed to ``torch.compile`` (e.g. ``"reduce-overhead"`` for CUDA
            graphs, ``"max-autotune-no-cudagraphs"``); ``None`` = the default mode.
        stencil_backend: stencil implementation, ``"auto"`` (flat padded layout for the
            gradient-free adjoint solves, ``torch.roll`` reference under autograd), ``"flat"`` or
            ``"roll"`` (see :mod:`~nefi.operators.pde.stencil`).
        depth_spacing: thicknesses of the depth cells (non-uniform depth grid, see
            :class:`~nefi.operators.pde.stencil.DiffusionStencil`); ``None`` = uniform.
        step_dt: the size of every implicit step (``n_steps`` entries) when they differ (e.g.
            short steps right after a flash); ``None``: all steps are ``dt``. Each distinct size
            has its own system ``A = I − Δt_n L(α)`` (:class:`StepSystems`).
    """

    spacing: tuple[float, ...]
    dt: float
    n_steps: int
    obs_steps: tuple[int, ...]
    bc: BoundarySpec
    face_mode: str = "harmonic"
    solver: str = "jacobi"
    inner_iters: int = 50
    cg_tol: float = 1e-6
    cg_max_iter: int = 200
    cg_precond: bool = True
    assembly: str = "fused"
    compile: bool = False
    compile_mode: str | None = None
    stencil_backend: str = "auto"
    depth_spacing: tuple[float, ...] | None = None
    step_dt: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.step_dt is not None:
            steps = tuple(float(s) for s in self.step_dt)
            if len(steps) != int(self.n_steps) or not all(s > 0 for s in steps):
                raise ConfigError(f"step_dt needs {self.n_steps} positive step sizes")
            object.__setattr__(self, "step_dt", None if len(set(steps)) == 1 else steps)
            if len(set(steps)) == 1:
                object.__setattr__(self, "dt", steps[0])
        if self.solver not in SOLVERS:
            raise ConfigError(f"unknown inner solver {self.solver!r}; use one of {SOLVERS}")
        if self.stencil_backend not in STENCIL_BACKENDS:
            raise ConfigError(
                f"unknown stencil backend {self.stencil_backend!r}; use one of {STENCIL_BACKENDS}"
            )
        if self.assembly not in ASSEMBLY_MODES:
            raise ConfigError(f"unknown assembly {self.assembly!r}; use one of {ASSEMBLY_MODES}")
        if self.dt <= 0 or self.n_steps < 1:
            raise ConfigError("need dt > 0 and n_steps >= 1")
        obs = tuple(int(n) for n in self.obs_steps)
        if not obs or any(n < 0 or n > self.n_steps for n in obs):
            raise ConfigError(f"obs_steps must lie in [0, {self.n_steps}], got {obs}")
        if list(obs) != sorted(set(obs)):
            raise ConfigError("obs_steps must be sorted and unique")
        object.__setattr__(self, "obs_steps", obs)
        object.__setattr__(self, "depth_spacing", check_depth_spacing(self.depth_spacing, bc=None))
        if self.depth_spacing is not None and self.bc.periodic(self.bc.ndim - 1):
            raise ConfigError("non-uniform depth cells need a non-periodic last (depth) axis")

    @property
    def ndim(self) -> int:
        return len(self.spacing)

    @property
    def depth_mean(self) -> float:
        """Mean depth cell thickness ``h̄`` (``Δz`` on a uniform grid)."""
        if self.depth_spacing is None:
            return float(self.spacing[-1])
        return sum(self.depth_spacing) / len(self.depth_spacing)

    def step(self, n: int) -> float:
        """Size of implicit step ``n`` (``1..n_steps``)."""
        return self.dt if self.step_dt is None else self.step_dt[n - 1]

    def stencil(
        self,
        alpha: torch.Tensor,
        robin_h: float | torch.Tensor | None = None,
        front_h: float | torch.Tensor | None = None,
    ) -> DiffusionStencil:
        """The stencil of ``L(α)``; ``robin_h`` / ``front_h`` override the coefficients of
        ``bc`` (tensors stay differentiable)."""
        return DiffusionStencil(
            alpha,
            self.spacing,
            self.bc,
            self.face_mode,
            robin_h,
            backend=self.stencil_backend,
            front_h=front_h,
            depth_spacing=self.depth_spacing,
        )


def surface(T: torch.Tensor) -> torch.Tensor:
    """Observed front surface: the first slice along the last (through-thickness) axis."""
    return T[..., 0]


class StepSystems:
    """The implicit systems ``A = I − Δt_n L(α)`` of a rollout with steps of different sizes
    (``cfg.step_dt``): one :class:`ImplicitSystem` per distinct size, built lazily from one
    stencil. ``systems(n)`` is the system of step ``n``; with equal steps it always returns
    ``first``."""

    def __init__(
        self,
        stencil: DiffusionStencil | None,
        cfg: HeatSolveConfig,
        first: ImplicitSystem | None = None,
    ) -> None:
        self.stencil, self.cfg = stencil, cfg
        self._by_dt: dict[float, ImplicitSystem] = {}
        if first is not None:
            self._by_dt[float(first.dt) if cfg.step_dt is not None else cfg.dt] = first

    def __call__(self, n: int) -> ImplicitSystem:
        dt = self.cfg.step(n)
        hit = self._by_dt.get(dt)
        if hit is None:
            if self.stencil is None:  # pragma: no cover - internal
                raise ConfigError("no stencil to build the system of a new step size")
            hit = self._by_dt[dt] = self.stencil.system(dt)
        return hit

    @property
    def mass(self) -> torch.Tensor | None:
        first = next(iter(self._by_dt.values()), None)
        if first is not None:
            return first.mass
        return None if self.stencil is None else self.stencil.mass


def _step_systems(system, cfg: HeatSolveConfig, alpha, robin_h, front_h) -> StepSystems:
    if isinstance(system, StepSystems):
        return system
    if system is None:
        st = cfg.stencil(alpha, robin_h, front_h)
        return StepSystems(st, cfg, st.system(cfg.dt) if cfg.step_dt is None else None)
    return StepSystems(getattr(system, "stencil", None), cfg, system)


#: ``iters`` fused Jacobi sweeps ``x ← D⁻¹b + Σ_j W_j ⊙ shift_j(x)`` (NeFTY Eq. 24), ``torch.roll``
#: reference — the function ``compile=True`` hands to ``torch.compile``.
_jacobi_sweeps = _jacobi_sweeps_roll

_COMPILED: dict[tuple, Callable | None] = {}
log = logging.getLogger("nefi")


def _uses_cudagraphs(mode: str | None) -> bool:
    """Whether a ``torch.compile`` mode captures CUDA graphs (outputs are replay-owned)."""
    return bool(mode) and mode in ("reduce-overhead", "max-autotune")


def _compiled_sweeps(mode: str | None, solver: str = "jacobi") -> Callable | None:
    """Lazily ``torch.compile`` the reference sweeps (``None`` if compilation is unavailable)."""
    key = (mode, solver)
    if key not in _COMPILED:
        fn = _jacobi_sweeps_roll if solver == "jacobi" else _chebyshev_sweeps_roll
        try:
            _COMPILED[key] = torch.compile(fn, mode=mode, dynamic=False)
        except Exception as e:  # pragma: no cover - platform dependent
            log.warning("torch.compile unavailable (%s); using eager %s sweeps", e, solver)
            _COMPILED[key] = None
    return _COMPILED[key]


def solve_step(
    system: ImplicitSystem,
    b: torch.Tensor,
    x0: torch.Tensor | None,
    cfg: HeatSolveConfig,
) -> torch.Tensor:
    """Solve ``A x = b`` with the configured inner solver, warm-started from ``x0``.

    The Jacobi path uses the fused sweep ``x ← D⁻¹b + Σ_j W_j ⊙ shift_j(x)`` (identical to
    NeFTY Eq. 24, ``x ← D⁻¹(b − R x)``, with one fewer tensor op per sweep) on the flat padded
    layout (:meth:`ImplicitSystem.jacobi_sweeps`); ``"chebyshev"`` accelerates the same sweeps
    (:meth:`ImplicitSystem.chebyshev_sweeps`); ``"line"`` solves every depth line exactly
    (:meth:`ImplicitSystem.line_sweeps`). With ``cfg.compile`` the gradient-free Jacobi /
    Chebyshev sweeps run through ``torch.compile`` (the ``torch.roll`` reference, which inductor
    fuses per sweep). On non-uniform depth cells CG runs on the symmetric ``M A x = M b``.
    """
    x = b if x0 is None else x0
    if cfg.solver == "line":
        return system.line_sweeps(b, x, cfg.inner_iters)
    if cfg.solver in ("jacobi", "chebyshev"):
        if cfg.compile and not torch.is_grad_enabled():
            fn = _compiled_sweeps(cfg.compile_mode, cfg.solver)
            if fn is not None:
                weights = system.jacobi_sweep_weights()
                last = system.chebyshev_omegas(cfg.inner_iters) if cfg.solver != "jacobi" else None
                graphs = _uses_cudagraphs(cfg.compile_mode) and b.device.type == "cuda"
                try:
                    if graphs:  # CUDA graphs: the output buffer is reused by the next replay
                        cudagraph_mark_step_begin()
                    if last is None:
                        out = fn(b, x, system.inv_diag, weights, cfg.inner_iters)
                    elif cfg.inner_iters > 0:
                        out = fn(b, x, system.inv_diag, weights, last)
                    else:
                        return x
                    return out.clone() if graphs else out
                except Exception as e:  # pragma: no cover - platform dependent
                    log.warning(
                        "compiled %s sweeps failed (%s); falling back to eager", cfg.solver, e
                    )
                    _COMPILED[(cfg.compile_mode, cfg.solver)] = None
        if cfg.solver == "jacobi":
            return system.jacobi_sweeps(b, x, cfg.inner_iters)
        return system.chebyshev_sweeps(b, x, cfg.inner_iters)
    m = getattr(system, "mass", None)
    if m is None:
        x, _ = conjugate_gradient(
            system.apply,
            b,
            x,
            tol=cfg.cg_tol,
            max_iter=cfg.cg_max_iter,
            precond=system.diag if cfg.cg_precond else None,
        )
        return x
    x, _ = conjugate_gradient(  # M A is symmetric positive definite
        lambda v: m * system.apply(v),
        m * b,
        x,
        tol=cfg.cg_tol,
        max_iter=cfg.cg_max_iter,
        precond=m * system.diag if cfg.cg_precond else None,
    )
    return x


def rollout(
    alpha: torch.Tensor,
    T0: torch.Tensor,
    cfg: HeatSolveConfig,
    *,
    keep_states: bool = False,
    residuals: bool = False,
    step_fn: Callable | None = None,
    n_steps: int | None = None,
    system: ImplicitSystem | StepSystems | None = None,
    robin_h: float | torch.Tensor | None = None,
    front_h: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, list[float] | None]:
    """Run the implicit-Euler recurrence (NeFTY Eq. 8) and collect the observed surface frames.

    Runs under the ambient autograd mode, so with gradients enabled it is the unrolled reference
    (``grad_mode="autograd"``). ``step_fn(system, b, x0) -> x`` overrides the per-step solve (used
    by the checkpointed mode).

    Args:
        alpha / T0 / cfg: diffusivity, initial state and solve configuration.
        keep_states: also return the states ``T^1..T^{n_steps}``.
        residuals: also return the relative residual ``‖A T^n − T^{n−1}‖ / ‖T^{n−1}‖`` per step.
        step_fn: optional per-step solve override.
        n_steps: number of steps to run (default: up to the last observed step; later states
            cannot influence the observations).
        system: a prebuilt ``cfg.stencil(alpha).system(cfg.dt)`` or :class:`StepSystems` (the
            adjoint reuses it for the backward sweep).
        robin_h / front_h: Robin coefficients overriding ``cfg.bc`` (floats or tensors).

    Returns:
        ``(frames, states, residuals)``: frames ``(n_obs, *surface)``; states ``(n_steps, *grid)``
        or ``None``; residual list or ``None``.
    """
    systems = _step_systems(system, cfg, alpha, robin_h, front_h)
    obs = set(cfg.obs_steps)
    frames = [surface(T0)] if 0 in obs else []
    states = [] if keep_states else None
    res: list[float] | None = [] if residuals else None
    T = T0
    last = max(cfg.obs_steps) if n_steps is None else max(int(n_steps), max(cfg.obs_steps))
    for n in range(1, last + 1):
        b = T
        system = systems(n)
        T = solve_step(system, b, b, cfg) if step_fn is None else step_fn(system, b, b)
        if res is not None:
            with torch.no_grad():
                r = torch.linalg.vector_norm(system.apply(T) - b)
                res.append(float(r / torch.linalg.vector_norm(b).clamp_min(1e-30)))
        if states is not None:
            states.append(T)
        if n in obs:
            frames.append(surface(T))
    return (
        torch.stack(frames),
        torch.stack(states) if states is not None else None,
        res,
    )


def _needs(ctx, i: int) -> bool:
    """``ctx.needs_input_grad[i]``, False for inputs that were not passed."""
    return len(ctx.needs_input_grad) > i and bool(ctx.needs_input_grad[i])


def _coefficient_grad(s: torch.Tensor, h: torch.Tensor, scale: float) -> torch.Tensor:
    """``dJ/dh = scale · Σ ν T`` over the face cells, reduced to the shape of ``h`` (0-d or a
    map of the in-plane shape)."""
    g = s * scale
    g = g.sum() if h.ndim == 0 else g.sum_to_size(h.shape)
    return g.to(dtype=h.dtype, device=h.device)


class ImplicitEulerAdjoint(torch.autograd.Function):
    """Discrete adjoint of the implicit-Euler heat solve (NeFTY Eq. 10–11, App. D.3 Eq. 25–27).

    ``ImplicitEulerAdjoint.apply(alpha, T0, cfg[, robin_h, front_h]) -> frames`` with ``frames``
    the stacked front surfaces at ``cfg.obs_steps``. Forward stores only the detached trajectory;
    backward runs ``A μ^n = μ^{n+1} + ∂ℓ^n/∂T^n`` backwards in time with the same inner solver
    (for ``ν = M⁻¹ μ`` on non-uniform depth cells, see the module docstring) and returns
    ``dJ/dα = Δt Σ_n (μ^n)ᵀ ∂(L(α)T^n)/∂α``, ``dJ/dT^0 = μ^1`` and, for tensor Robin
    coefficients, ``dJ/dh``. Not twice differentiable.
    """

    @staticmethod
    def forward(
        ctx,
        alpha: torch.Tensor,
        T0: torch.Tensor,
        cfg: HeatSolveConfig,
        robin_h: torch.Tensor | None = None,
        front_h: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.no_grad():
            alpha_d, T0_d = alpha.detach(), T0.detach()
            hb = robin_h.detach() if torch.is_tensor(robin_h) else robin_h
            hf = front_h.detach() if torch.is_tensor(front_h) else front_h
            need_h = _needs(ctx, 3) or _needs(ctx, 4)
            need_states = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or need_h
            systems = _step_systems(None, cfg, alpha_d, hb, hf)
            frames, states, _ = rollout(alpha_d, T0_d, cfg, keep_states=need_states, system=systems)
        ctx.cfg = cfg
        ctx.coefficients = (hb, hf)
        # the backward solves with the same matrices (Aᵀ = A, or A for ν on non-uniform cells):
        # keep the O(N_g) system tensors instead of rebuilding the face conductances from α
        ctx.system = systems if need_states else None
        if states is None:  # no input needs a gradient (only reachable via direct .apply)
            states = torch.empty(0, *alpha_d.shape, dtype=alpha_d.dtype, device=alpha_d.device)
        # the detached trajectory T^1..T^{n_last}: O(N_g N_t). Saved as a regular saved tensor so
        # saved-tensor hooks (e.g. torch.autograd.graph.save_on_cpu) can offload it.
        ctx.save_for_backward(alpha_d, states)
        return frames

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_frames: torch.Tensor):
        cfg: HeatSolveConfig = ctx.cfg
        alpha, states = ctx.saved_tensors
        need_alpha, need_T0 = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        need_hb, need_hf = _needs(ctx, 3), _needs(ctx, 4)
        hb, hf = ctx.coefficients
        grid = tuple(alpha.shape)
        systems = ctx.system
        if systems is None:  # pragma: no cover - defensive (forward always stores it)
            systems = _step_systems(None, cfg, alpha, hb, hf)
        ctx.system = None
        mass = systems.mass  # None on a uniform grid: ν = μ
        g_step = dict(zip(cfg.obs_steps, grad_frames.unbind(0)))
        lateral = grid[:-1]

        fused = cfg.assembly == "fused"
        acc: _FaceProducts | None = None
        grads_ps: list[torch.Tensor] | None = None
        leaves: list[torch.Tensor] = []
        stencil_g = None
        if need_alpha and fused:
            acc = _FaceProducts(grid, alpha, cfg.stencil_backend)
        if not fused and (need_alpha or need_hb or need_hf):
            with torch.enable_grad():
                a_leaf = alpha.detach().requires_grad_(need_alpha)
                hb_leaf = hb.detach().requires_grad_(True) if need_hb else hb
                hf_leaf = hf.detach().requires_grad_(True) if need_hf else hf
                stencil_g = cfg.stencil(a_leaf, hb_leaf, hf_leaf)
            leaves = [
                t for t, need in ((a_leaf, need_alpha), (hb_leaf, need_hb), (hf_leaf, need_hf))
                if need
            ]  # fmt: skip
            grads_ps = [torch.zeros_like(t) for t in leaves]
        kw = {"device": alpha.device, "dtype": alpha.dtype}
        s_back = torch.zeros(lateral, **kw) if need_hb and fused else None
        s_front = torch.zeros(lateral, **kw) if need_hf and fused else None
        inv_m0 = None if mass is None else 1.0 / mass[0]

        nu_next: torch.Tensor | None = None
        last = max(n for n in cfg.obs_steps)  # μ^n = 0 for every n after the last observation
        for n in range(last, 0, -1):
            if n in g_step:
                rhs = torch.zeros(grid, **kw) if nu_next is None else nu_next.clone()
                if inv_m0 is None:
                    rhs[..., 0] += g_step[n]
                else:
                    rhs[..., 0] += g_step[n] * inv_m0
            else:  # the solvers never write into their right-hand side
                rhs = torch.zeros(grid, **kw) if nu_next is None else nu_next
            nu = solve_step(systems(n), rhs, rhs, cfg)  # Aᵀ = A (App. D.2 / D.3); ν: A
            Tn = states[n - 1] if need_alpha or need_hb or need_hf else None
            w = cfg.step(n) / cfg.dt  # 1 with equal steps: the products are scaled by Δt below
            if acc is not None:
                acc.add(nu, Tn, w)
            if s_back is not None:
                s_back.addcmul_(nu[..., -1], Tn[..., -1], value=w)
            if s_front is not None:
                s_front.addcmul_(nu[..., 0], Tn[..., 0], value=w)
            if stencil_g is not None:
                with torch.enable_grad():
                    gs = torch.autograd.grad(
                        stencil_g.apply(Tn),
                        leaves,
                        grad_outputs=nu if mass is None else nu * mass,
                        retain_graph=True,
                    )
                for buf, g in zip(grads_ps, gs):
                    buf.add_(g, alpha=cfg.step(n))
            nu_next = nu

        grad_alpha = grad_hb = grad_hf = None
        if grads_ps is not None:
            it = iter(grads_ps)
            grad_alpha = next(it) if need_alpha else None
            grad_hb = next(it) if need_hb else None
            grad_hf = next(it) if need_hf else None
        if acc is not None:
            S = acc.result()
            with torch.enable_grad():
                a_leaf = alpha.detach().requires_grad_(True)
                conds = face_conductances(
                    a_leaf, cfg.spacing, cfg.bc, cfg.face_mode, cfg.depth_spacing
                )
                obj = -cfg.dt * sum((c * s).sum() for c, s in zip(conds, S))
                (grad_alpha,) = torch.autograd.grad(obj, a_leaf)
        # the sinks of the symmetric form are h / h̄ on the face cells: dJ/dh = −Δt/h̄ Σ ν T
        scale = -cfg.dt / cfg.depth_mean
        if s_back is not None:
            grad_hb = _coefficient_grad(s_back, hb, scale)
        if s_front is not None:
            grad_hf = _coefficient_grad(s_front, hf, scale)

        grad_T0 = None
        if need_T0:
            if nu_next is None:
                grad_T0 = torch.zeros(grid, **kw)
            else:
                grad_T0 = nu_next.clone() if mass is None else nu_next * mass  # μ^1 = M ν^1
            if 0 in g_step:
                grad_T0[..., 0] += g_step[0]
        grads = (grad_alpha, grad_T0, None, grad_hb, grad_hf)
        return grads[: len(ctx.needs_input_grad)]


def _fdiff(x: torch.Tensor, axis: int) -> torch.Tensor:
    return torch.roll(x, shifts=-1, dims=axis) - x


class _FaceProducts:
    """Accumulator of the per-face products ``S_a = Σ_n (Δ_a μ^n)(Δ_a T^n)`` of the fused adjoint
    assembly (forward differences with periodic wrap; the boundary faces of non-periodic axes are
    masked later by their zero conductance).

    The flat path (:class:`~nefi.operators.pde.stencil.FlatLayout`) gathers ``μ`` and ``T`` into
    persistent padded buffers and accumulates in range layout: 11 kernels per time step in 3-D
    (2 gathers + 3 × (2 differences + 1 fused multiply-add)), no allocations, instead of 15
    (3 × (2 rolls + 2 differences + 1 fused multiply-add)).
    """

    def __init__(self, grid: tuple[int, ...], like: torch.Tensor, backend: str) -> None:
        self.grid = grid
        self.flat = _use_flat(backend, like)
        kw = {"device": like.device, "dtype": like.dtype}
        if not self.flat:
            self.S = [torch.zeros(grid, **kw) for _ in grid]
            return
        from .stencil import flat_layout

        lay = self.lay = flat_layout(grid, like.device)
        self.S = [torch.zeros(lay.length, **kw) for _ in grid]
        self.Pm = torch.empty(lay.n_padded, **kw)
        self.Pt = torch.empty(lay.n_padded, **kw)
        self.dm = torch.empty(lay.length, **kw)
        self.dt = torch.empty(lay.length, **kw)
        self.cm, self.ct = lay.center(self.Pm), lay.center(self.Pt)
        self.vm = [lay.neighbor(self.Pm, 2 * ax) for ax in range(len(grid))]  # +e_ax
        self.vt = [lay.neighbor(self.Pt, 2 * ax) for ax in range(len(grid))]

    def add(self, mu: torch.Tensor, T: torch.Tensor, weight: float = 1.0) -> None:
        """``S_a += weight · (Δ_a μ)(Δ_a T)`` (``weight``: the step's ``Δt_n / Δt``)."""
        if not self.flat:
            for ax in range(len(self.S)):
                self.S[ax].addcmul_(_fdiff(mu, ax), _fdiff(T, ax), value=weight)
            return
        lay = self.lay
        torch.index_select(mu.reshape(-1), 0, lay.pad_from_grid, out=self.Pm)
        torch.index_select(T.reshape(-1), 0, lay.pad_from_grid, out=self.Pt)
        for ax in range(len(self.S)):
            torch.sub(self.vm[ax], self.cm, out=self.dm)
            torch.sub(self.vt[ax], self.ct, out=self.dt)
            self.S[ax].addcmul_(self.dm, self.dt, value=weight)

    def result(self) -> list[torch.Tensor]:
        """``S_a`` on the grid."""
        if not self.flat:
            return self.S
        return [self.lay.from_range(s) for s in self.S]


def implicit_euler_frames(
    alpha: torch.Tensor,
    T0: torch.Tensor,
    cfg: HeatSolveConfig,
    grad_mode: str = "adjoint",
    robin_h: float | torch.Tensor | None = None,
    front_h: float | torch.Tensor | None = None,
) -> torch.Tensor:
    """Observed surface frames of the implicit-Euler heat solve with the chosen gradient mode.

    Args:
        alpha: diffusivity on the grid.
        T0: initial (ambient-shifted) temperature on the grid.
        cfg: solve configuration.
        grad_mode: ``"adjoint"`` (discrete adjoint, default), ``"autograd"`` (back-propagation
            through the unrolled inner solver, ``O(K N_g N_t)`` memory — reference) or
            ``"checkpoint"`` (``torch.utils.checkpoint`` per time step: recompute the inner
            iterations of one step during backward).
        robin_h / front_h: back- / front-face Robin coefficients overriding ``cfg.bc``; tensors
            (0-d or of the in-plane shape) receive gradients in every mode.
    """
    if grad_mode not in GRAD_MODES:
        raise ConfigError(f"unknown grad_mode {grad_mode!r}; use one of {GRAD_MODES}")
    hs = [h for h in (robin_h, front_h) if torch.is_tensor(h)]
    if not torch.is_grad_enabled() or not (
        alpha.requires_grad or T0.requires_grad or any(h.requires_grad for h in hs)
    ):
        with torch.no_grad():
            return rollout(alpha, T0, cfg, robin_h=robin_h, front_h=front_h)[0]
    if grad_mode == "adjoint":
        if robin_h is None and front_h is None:
            return ImplicitEulerAdjoint.apply(alpha, T0, cfg)
        return ImplicitEulerAdjoint.apply(alpha, T0, cfg, robin_h, front_h)
    if grad_mode == "autograd":
        return rollout(alpha, T0, cfg, robin_h=robin_h, front_h=front_h)[0]
    return _checkpointed(alpha, T0, cfg, robin_h, front_h)


def _checkpointed(
    alpha: torch.Tensor,
    T0: torch.Tensor,
    cfg: HeatSolveConfig,
    robin_h: float | torch.Tensor | None = None,
    front_h: float | torch.Tensor | None = None,
) -> torch.Tensor:
    from torch.utils.checkpoint import checkpoint

    def step_fn(system: ImplicitSystem, b: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        # pass every tensor the solve depends on explicitly so the recomputation is exact
        tensors = [system.diag, *system.offdiag]
        n_off = len(system.offdiag)

        def run(b_: torch.Tensor, diag_: torch.Tensor, *off: torch.Tensor) -> torch.Tensor:
            sys_ = _SystemView(system.ndim, diag_, list(off[:n_off]), system.backend, system.mass)
            return solve_step(sys_, b_, b_, cfg)

        return checkpoint(run, b, *tensors, use_reentrant=False)

    return rollout(alpha, T0, cfg, step_fn=step_fn, robin_h=robin_h, front_h=front_h)[0]


class _SystemView(ImplicitSystem):
    """An :class:`ImplicitSystem` rebuilt from explicit tensors (for checkpoint recomputation)."""

    def __init__(
        self,
        ndim: int,
        diag: torch.Tensor,
        offdiag: Sequence[torch.Tensor],
        backend: str = "auto",
        mass: torch.Tensor | None = None,
    ) -> None:
        self.ndim = ndim
        self.diag = diag
        self.offdiag = list(offdiag)
        self.inv_diag = 1.0 / diag
        self.mass = mass
        self._jacobi_w = None
        self._flat = {}
        self.backend = backend
        self.dt = float("nan")
        self.stencil = None  # type: ignore[assignment]
