"""Differentiable 3-D heat conduction: implicit-Euler forward model and an explicit data simulator.

* :class:`HeatOperator` — the NeFTY forward map ``α ↦ Π_Γ T^n(α)`` (NeFTY §4.2–4.3): finite-volume
  ``L(α)`` with harmonic-mean faces (Prop. 1), implicit Euler ``A(α)T^{n+1} = T^n`` (Eq. 8) solved
  by ``K`` warm-started Jacobi sweeps (Eq. 24) or CG, gradients by the discrete adjoint
  (Eq. 10–11). Fields ``{"alpha": (*grid)}`` → observed front-surface frames
  ``(n_obs, *grid[:-1])``. Options for recorded data (all off by default): non-uniform depth cells
  (``depth_spacing`` / ``depth_grading``; the field stays on the domain's uniform grid), Robin
  coefficients of the back and front faces as call arguments (``robin_h=`` / ``front_h=``,
  differentiable tensors), a flash of finite length seen some time after it started
  (:class:`FlashPulse`, differentiable ``time_offset=``), an in-plane amplitude map
  (``amplitude=``) and a front-face read-out (``readout="surface"``).
* :class:`ExplicitHeatSimulator` — an *independent* forward-Euler finite-volume simulator in float64
  with the adaptive substepping of NeFTY App. E.1, used only to generate synthetic data (the
  inverse-crime guard: different time integrator, different BC implementation, higher precision).
* Initial conditions of NeFTY App. A.5: :class:`GaussianFlash` (synthetic benchmark),
  :class:`UniformFlash` (real PVC) and :class:`FlashPulse` (a flash of finite length, timed
  relative to the first frame). Temperatures are ambient-shifted (App. D.2).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn

from ...domain import Domain
from ...errors import ConfigError, ShapeError
from ...registry import register
from ...utils.tensor import resample, shape_tuple
from ..base import Fields, Operator
from .adjoint import (
    ASSEMBLY_MODES,
    GRAD_MODES,
    SOLVERS,
    HeatSolveConfig,
    implicit_euler_frames,
    rollout,
)
from .stencil import FACE_MODES, BoundarySpec

log = logging.getLogger("nefi")

__all__ = [
    "DEPTH_AVERAGES",
    "INITIAL_CONDITIONS",
    "READOUTS",
    "DepthGrid",
    "ExplicitHeatSimulator",
    "FlashPulse",
    "GaussianFlash",
    "HeatOperator",
    "InitialCondition",
    "UniformFlash",
    "explicit_substeps",
    "graded_spacing",
]

#: how the field's uniform depth cells are averaged onto non-uniform solver cells
DEPTH_AVERAGES = ("harmonic", "arithmetic")
#: what the operator returns for each observed frame
READOUTS = ("cell", "surface")
_SQRT_PI = math.sqrt(math.pi)
_TINY = 1e-300


# --------------------------------------------------------------------------------------------
# initial conditions (NeFTY App. A.5)
# --------------------------------------------------------------------------------------------
class InitialCondition:
    """Callable ``(domain, shape=None) -> T0`` evaluated at cell centres (ambient-shifted).

    Subclasses with ``resolves_depth = True`` also accept ``depth_edges`` (the face positions of
    non-uniform depth cells) and return exact cell averages on those cells.
    """

    #: ``__call__`` accepts ``depth_edges=`` (cell averages on non-uniform depth cells)
    resolves_depth: bool = False

    def __call__(self, domain: Domain, shape: Sequence[int] | None = None) -> torch.Tensor:
        raise NotImplementedError

    def to_dict(self) -> dict:
        return {"type": type(self).__name__}


def _gauss_profile(
    lo: float,
    hi: float,
    n: int,
    center: float,
    width: float,
    cell_average: bool,
    images: int = 0,
    edges: Sequence[float] | None = None,
) -> torch.Tensor:
    """1-D Gaussian ``exp(-(x-c)²/(2w²))`` on the ``n`` cells of ``[lo, hi]``: cell averages (exact,
    via ``erf``) or cell-centre samples; ``images > 0`` adds periodic images ``c ± kL``.
    ``edges`` gives the faces of non-uniform cells instead (no images)."""
    L = hi - lo
    if edges is None:
        h = L / n
        e = lo + h * torch.arange(n + 1, dtype=torch.float64)
    else:
        e = torch.as_tensor(tuple(edges), dtype=torch.float64)
        n = e.numel() - 1
        h = e[1:] - e[:-1]
    centres = 0.5 * (e[1:] + e[:-1])
    out = torch.zeros(n, dtype=torch.float64)
    for k in range(-images, images + 1):
        c = center + k * L
        if cell_average:
            s2w = math.sqrt(2.0) * width
            cdf = torch.special.erf((e - c) / s2w)
            out = out + width * math.sqrt(math.pi / 2.0) * (cdf[1:] - cdf[:-1]) / h
        else:
            out = out + torch.exp(-((centres - c) ** 2) / (2.0 * width**2))
    return out


def _depth_shape(domain: Domain, shape, depth_edges) -> tuple[int, ...]:
    shape = domain.shape if shape is None else shape_tuple(shape)
    if depth_edges is not None:
        shape = (*shape[:-1], len(depth_edges) - 1)
    return shape


def _f64(x, device: torch.device | None = None) -> torch.Tensor:
    """A number or tensor as a float64 tensor on ``device`` (tensors keep their graph)."""
    if torch.is_tensor(x):
        return x.to(dtype=torch.float64, device=device if device is not None else x.device)
    return torch.tensor(float(x), dtype=torch.float64, device=device)


def _device_of(*values) -> torch.device:
    """The device of the first tensor among ``values`` (CPU without any)."""
    for v in values:
        if torch.is_tensor(v):
            return v.device
    return torch.device("cpu")


def _edges64(edges, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(edges):
        return edges.to(dtype=torch.float64, device=device)
    return torch.tensor(tuple(float(z) for z in edges), dtype=torch.float64, device=device)


def _layer_ratio(q: torch.Tensor, h0: float) -> torch.Tensor:
    """Front-face value / average over the first ``h0`` of the layer ``exp(−z² / (4 q))``
    (``q = α × age``): ``h0 / (√(π q) erf(h0 / (2 √q)))``; 1 for ``h0 ≪ √q``."""
    q = q.clamp_min(_TINY)
    return h0 / (torch.sqrt(math.pi * q) * torch.special.erf(h0 / (2.0 * torch.sqrt(q))))


class GaussianFlash(InitialCondition):
    """Gaussian post-flash profile of the synthetic benchmark (NeFTY App. A.5)::

        T0 = A exp(-((x-x_c)² + (y-y_c)²) / (2 w_xy²)) · exp(-z² / (2 w_z²))

    with ``z`` the depth below the front face. By default each cell holds the exact **cell
    average** of the profile (finite-volume initialization), so the deposited heat is independent
    of the grid resolution — important for coarse multiscale stages and supersampled data, since
    ``w_z`` spans only a few cells. On periodic lateral axes the lateral Gaussian is periodized
    (sum over the nearest images), i.e. a periodic array of flashes.

    Args:
        amplitude: deposited pulse amplitude ``A`` (ambient-shifted temperature units).
        width_xy: lateral pulse width ``w_xy``.
        width_z: absorption depth ``w_z ≪ H`` (not given in the paper; 0.2 by default, see
            ``docs/instances/thermal_tomography.md`` for why not thinner).
        center: lateral footprint centre ``(x_c, y_c)`` (default: domain centre).
        periodic: periodize laterally (match periodic lateral boundary conditions).
        cell_average: cell averages (default) instead of cell-centre samples.
    """

    resolves_depth = True

    def __init__(
        self,
        amplitude: float = 100.0,
        width_xy: float = 2.5,
        width_z: float = 0.2,
        center: Sequence[float] | None = None,
        periodic: bool = True,
        cell_average: bool = True,
    ) -> None:
        self.amplitude, self.width_xy = float(amplitude), float(width_xy)
        self.width_z = float(width_z)
        self.center = None if center is None else tuple(float(c) for c in center)
        self.periodic = bool(periodic)
        self.cell_average = bool(cell_average)

    def __call__(
        self,
        domain: Domain,
        shape: Sequence[int] | None = None,
        depth_edges: Sequence[float] | None = None,
    ) -> torch.Tensor:
        shape = _depth_shape(domain, shape, depth_edges)
        out = torch.full((), self.amplitude, dtype=torch.float64)
        for ax in range(domain.ndim - 1):
            lo, hi = domain.extent[ax]
            xc = 0.5 * (lo + hi) if self.center is None else self.center[ax]
            images = 2 if self.periodic else 0
            prof = _gauss_profile(lo, hi, shape[ax], xc, self.width_xy, self.cell_average, images)
            view = [1] * domain.ndim
            view[ax] = shape[ax]
            out = out * prof.view(view)
        lo, hi = domain.extent[-1]
        pz = _gauss_profile(
            lo, hi, shape[-1], lo, self.width_z, self.cell_average, edges=depth_edges
        )
        return (out * pz).expand(shape).contiguous()

    def surface_ratio(self, h0: float, times: torch.Tensor, alpha) -> torch.Tensor:
        """Front-face value / first-cell average of the depth profile at ``times`` after frame
        0 in a homogeneous half-space of diffusivity ``alpha`` (the layer stays Gaussian with
        ``w_t² = w_z² + 2 α t``)."""
        return _gaussian_ratio(self.width_z, h0, times, alpha)

    def to_dict(self) -> dict:
        return {
            "type": "gaussian_flash",
            "amplitude": self.amplitude,
            "width_xy": self.width_xy,
            "width_z": self.width_z,
            "center": self.center,
            "periodic": self.periodic,
            "cell_average": self.cell_average,
        }


def _gaussian_ratio(width0: float, h0: float, times: torch.Tensor, alpha) -> torch.Tensor:
    a = _f64(alpha)
    t = _f64(times, a.device).reshape(-1, *([1] * a.ndim))
    return _layer_ratio(0.5 * float(width0) ** 2 + a * t, float(h0))


class UniformFlash(InitialCondition):
    """Near-uniform front-face flash of the real-PVC setting (NeFTY App. A.5 / H.2)::

        T0 = A exp(-z² / (2 w_z²))

    (cell-averaged in ``z`` by default, see :class:`GaussianFlash`).
    """

    resolves_depth = True

    def __init__(self, amplitude: float = 100.0, width_z: float = 0.2, cell_average: bool = True):
        self.amplitude, self.width_z = float(amplitude), float(width_z)
        self.cell_average = bool(cell_average)

    def __call__(
        self,
        domain: Domain,
        shape: Sequence[int] | None = None,
        depth_edges: Sequence[float] | None = None,
    ) -> torch.Tensor:
        shape = _depth_shape(domain, shape, depth_edges)
        lo, hi = domain.extent[-1]
        pz = self.amplitude * _gauss_profile(
            lo, hi, shape[-1], lo, self.width_z, self.cell_average, edges=depth_edges
        )
        return pz.expand(shape).contiguous()

    def surface_ratio(self, h0: float, times: torch.Tensor, alpha) -> torch.Tensor:
        """See :meth:`GaussianFlash.surface_ratio`."""
        return _gaussian_ratio(self.width_z, h0, times, alpha)

    def to_dict(self) -> dict:
        return {
            "type": "uniform_flash",
            "amplitude": self.amplitude,
            "width_z": self.width_z,
            "cell_average": self.cell_average,
        }


def _i2erfc(u: torch.Tensor) -> torch.Tensor:
    """Second repeated integral of erfc, ``i²erfc(u) = ¼ [(1 + 2u²) erfc(u) − (2/√π) u e^{−u²}]``
    (``i²erfc(0) = 1/4``)."""
    return 0.25 * (
        (1.0 + 2.0 * u * u) * torch.special.erfc(u) - (2.0 / _SQRT_PI) * u * torch.exp(-u * u)
    )


def _flux_cells(edges: torch.Tensor, alpha: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Cell integrals of ``Φ(z, s)``, the temperature after a unit surface flux applied for a time
    ``s`` to an adiabatic half-space: ``∫ Φ dz = 4 s [i²erfc(z_k / a) − i²erfc(z_{k+1} / a)]``,
    ``a = 2 √(α s)`` (Carslaw & Jaeger §2.9)."""
    a = 2.0 * torch.sqrt((alpha * s).clamp_min(_TINY))
    i2 = _i2erfc(edges / a[..., None])
    return 4.0 * s[..., None] * (i2[..., :-1] - i2[..., 1:])


def _instant_cells(edges: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Cell integrals of the unit-energy instantaneous layer ``exp(−z²/(4q)) / √(π q)``."""
    a = 2.0 * torch.sqrt(q.clamp_min(_TINY))
    cdf = torch.special.erf(edges / a[..., None])
    return cdf[..., 1:] - cdf[..., :-1]


class FlashPulse(InitialCondition):
    """A front-face flash of finite length, as seen at frame 0 (the first observed frame).

    The lamp deposits ``energy`` per unit front-face area (the depth integral ``∫ T dz`` of the
    ambient-shifted temperature, temperature × length) at a constant rate during ``duration``,
    starting ``time_offset`` before frame 0, into a half-space of diffusivity ``alpha`` with an
    adiabatic front face. Frame 0 then holds (Carslaw & Jaeger, *Conduction of Heat in Solids*,
    §2.9)::

        T(z) = energy / duration · [Φ(z, τ) − Φ(z, τ − duration)],   τ = time_offset,
        Φ(z, s) = 2 √(α s) / α · ierfc(z / (2 √(α s)))      (unit surface flux for a time s)

    For ``duration = 0`` this is the Gaussian layer ``energy √(2/π) / w · exp(−z² / (2 w²))`` of
    width ``w = √(2 α τ)``, i.e. ``UniformFlash(energy · √(2/π) / w, w)``; ``width_z=w`` (instead
    of ``time_offset``) gives that layer directly. A pulse of the same energy acts like an
    instantaneous flash ``duration / 2`` later (equal second moment ``2 α (τ − duration / 2)``)
    and is slightly flatter under the face. Cell averages are exact (``erf`` / ``i²erfc``
    integrals), so the deposited heat is the same on every grid. Every argument may be a tensor
    (0-d, or of the in-plane shape for ``energy`` / ``alpha``); the layer is differentiable in all
    of them, and :class:`HeatOperator` accepts ``time_offset=`` per call.

    Args:
        energy: deposited heat per unit area, ``∫ T dz``.
        time_offset: time from the start of the flash to frame 0 (``≥ duration``; a shorter
            offset clips the pulse at frame 0).
        duration: length of the flash (0: instantaneous).
        alpha: diffusivity of the material under the front face (solver units). ``None``: the
            operator's front cells at each forward pass, per pixel (the layer follows the field).
        width_z: instead of ``time_offset``: the width of the equivalent instantaneous layer
            (``alpha`` is then not needed for frame 0).

    Example::

        ic = FlashPulse(energy=1.0, time_offset=0.17 / 36, duration=0.002 / 36, alpha=0.17)
        HEAT = HeatOperator(dom, ..., initial=ic)
        HEAT({"alpha": a}, time_offset=p["delay"])       # a fitted delay (tensor)
    """

    resolves_depth = True

    def __init__(
        self,
        energy=1.0,
        time_offset=None,
        duration=0.0,
        alpha=None,
        width_z=None,
    ) -> None:
        if time_offset is not None and width_z is not None:
            raise ConfigError("give FlashPulse either time_offset or width_z, not both")
        for name, v in (("energy", energy), ("duration", duration)):
            if not torch.is_tensor(v) and float(v) < 0:
                raise ConfigError(f"FlashPulse {name} must be >= 0, got {v}")
        for name, v in (("time_offset", time_offset), ("alpha", alpha), ("width_z", width_z)):
            if v is not None and not torch.is_tensor(v) and not float(v) > 0:
                raise ConfigError(f"FlashPulse {name} must be > 0, got {v}")
        if (
            time_offset is not None
            and not torch.is_tensor(time_offset)
            and not torch.is_tensor(duration)
            and float(duration) > float(time_offset)
        ):
            raise ConfigError(
                f"FlashPulse duration {duration} is longer than its time_offset {time_offset}"
            )
        if width_z is not None and not torch.is_tensor(duration) and float(duration) > 0:
            raise ConfigError(
                "width_z describes an instantaneous flash; use time_offset with a duration"
            )
        self.energy = energy
        self.time_offset = time_offset
        self.duration = duration
        self.alpha = alpha
        self.width_z = width_z

    @property
    def is_static(self) -> bool:
        """Frame 0 is fixed (plain numbers, the diffusivity given or not needed): the operator
        computes it once."""
        values = (self.energy, self.time_offset, self.duration, self.alpha, self.width_z)
        if any(torch.is_tensor(v) for v in values):
            return False
        return self.width_z is not None or self.alpha is not None

    def layer(self, edges, alpha=None, time_offset=None) -> torch.Tensor:
        """Cell averages of frame 0 on the depth cells with faces ``edges`` (depths below the
        front face; float64): shape ``(n,)``, or ``(*lateral, n)`` for in-plane tensors.
        ``alpha`` is used when the pulse has no diffusivity of its own; ``time_offset`` overrides
        the pulse's."""
        tau = time_offset if time_offset is not None else self.time_offset
        al_src = self.alpha if self.alpha is not None else alpha
        dev = _device_of(self.energy, tau, self.duration, al_src, self.width_z)
        e = _edges64(edges, dev)
        h = e[1:] - e[:-1]
        energy = _f64(self.energy, dev)
        if tau is None:
            if self.width_z is None:
                raise ConfigError("FlashPulse needs time_offset (or width_z)")
            w = _f64(self.width_z, dev)
            return energy[..., None] * _instant_cells(e, 0.5 * w * w) / h
        al = self._diffusivity(alpha, dev)
        tau, d = _f64(tau, dev), _f64(self.duration, dev)
        energy, al, tau, d = torch.broadcast_tensors(energy, al, tau, d)
        if not torch.is_tensor(self.duration) and float(self.duration) == 0.0:
            return energy[..., None] * _instant_cells(e, al * tau) / h
        small = d <= 1e-6 * tau
        d_safe = torch.where(small, torch.ones_like(d), d)
        s2 = (tau - d_safe).clamp_min(0.0)
        pulse = _flux_cells(e, al, tau) - _flux_cells(e, al, s2)
        finite = (energy / d_safe)[..., None] * pulse / h
        instant = energy[..., None] * _instant_cells(e, al * (tau - 0.5 * d)) / h
        return torch.where(small[..., None], instant, finite)

    def _diffusivity(self, alpha, device: torch.device | None = None) -> torch.Tensor:
        al = self.alpha if self.alpha is not None else alpha
        if al is None:
            raise ConfigError(
                "FlashPulse(alpha=None) takes the diffusivity of the operator's front cells; "
                "evaluate it through HeatOperator, or give alpha"
            )
        return _f64(al, device)

    def __call__(
        self,
        domain: Domain,
        shape: Sequence[int] | None = None,
        depth_edges: Sequence[float] | None = None,
    ) -> torch.Tensor:
        shape = _depth_shape(domain, shape, depth_edges)
        if depth_edges is None:
            lo, hi = domain.extent[-1]
            depth_edges = [lo + (hi - lo) * k / shape[-1] for k in range(shape[-1] + 1)]
        lo = float(depth_edges[0])
        prof = self.layer([float(z) - lo for z in depth_edges])
        if prof.ndim > 1:
            prof = prof.reshape(*prof.shape[:-1], *([1] * (len(shape) - prof.ndim)), shape[-1])
        return prof.expand(shape).contiguous()

    def surface_ratio(self, h0: float, times: torch.Tensor, alpha=None, time_offset=None):
        """Front-face value / first-cell average (cell thickness ``h0``) of the homogeneous
        half-space solution at ``times`` after frame 0 (the flash evolved further: ages
        ``τ + t``); ``(n_obs, *lateral)``."""
        tau = time_offset if time_offset is not None else self.time_offset
        al_src = self.alpha if self.alpha is not None else alpha
        dev = _device_of(al_src, tau, self.duration, self.width_z)
        al = self._diffusivity(alpha, dev)
        t = _f64(times, dev).reshape(-1, *([1] * al.ndim))
        h0 = float(h0)
        if tau is None:  # width_z form: an instantaneous layer of age w² / (2 α)
            w = _f64(self.width_z, dev)
            return _layer_ratio(0.5 * w * w + al * t, h0)
        tau, d = _f64(tau, dev), _f64(self.duration, dev)
        if not torch.is_tensor(self.duration) and float(self.duration) == 0.0:
            return _layer_ratio(al * (tau + t), h0)
        small = d <= 1e-6 * tau
        d_safe = torch.where(small, torch.ones_like(d), d)
        s1, s2 = tau + t, (tau - d_safe).clamp_min(0.0) + t

        def face(s):  # Φ(0, s) per unit flux
            return 2.0 * torch.sqrt(s.clamp_min(_TINY) / (math.pi * al))

        def first(s):  # ∫_0^h0 Φ(z, s) dz
            a = 2.0 * torch.sqrt((al * s).clamp_min(_TINY))
            return s - 4.0 * s * _i2erfc(h0 / a)

        finite = h0 * (face(s1) - face(s2)) / (first(s1) - first(s2))
        instant = _layer_ratio(al * (tau - 0.5 * d + t), h0)
        return torch.where(small, instant, finite)

    def to_dict(self) -> dict:
        def num(v):
            return None if v is None else (float(v.detach()) if torch.is_tensor(v) else float(v))

        return {
            "type": "flash_pulse",
            "energy": num(self.energy),
            "time_offset": num(self.time_offset),
            "duration": num(self.duration),
            "alpha": num(self.alpha),
            "width_z": num(self.width_z),
        }


INITIAL_CONDITIONS: dict[str, type[InitialCondition]] = {
    "gaussian_flash": GaussianFlash,
    "gaussian": GaussianFlash,
    "uniform_flash": UniformFlash,
    "flash": UniformFlash,
    "uniform": UniformFlash,
    "flash_pulse": FlashPulse,
    "pulse": FlashPulse,
}


def _resolve_initial(initial) -> InitialCondition | nn.Module | torch.Tensor | Callable:
    """``None`` → :class:`GaussianFlash`; a name or ``{"type": name, **kw}`` → built from
    :data:`INITIAL_CONDITIONS`; tensors, callables and modules are used as given."""
    if initial is None:
        return GaussianFlash()
    if isinstance(initial, str | dict):
        spec = {"type": initial} if isinstance(initial, str) else dict(initial)
        name = str(spec.pop("type", "")).lower()
        if name not in INITIAL_CONDITIONS:
            raise ConfigError(
                f"unknown initial condition {name!r}; known: {sorted(INITIAL_CONDITIONS)}"
            )
        return INITIAL_CONDITIONS[name](**spec)
    return initial


# --------------------------------------------------------------------------------------------
# non-uniform depth cells
# --------------------------------------------------------------------------------------------
def _geometric_ratio(first: float, n: int) -> float:
    """Ratio ``r`` of ``n`` geometric cells whose first cell is the fraction ``first`` of the
    total: ``first · (r^n − 1) / (r − 1) = 1``."""
    if not 0.0 < first < 1.0:
        raise ConfigError(f"the first cell must be a fraction in (0, 1) of the depth, got {first}")
    if n == 1:
        raise ConfigError("a graded depth grid needs at least 2 cells")

    def total(r: float) -> float:
        return first * n if abs(r - 1.0) < 1e-12 else first * (r**n - 1.0) / (r - 1.0)

    lo, hi = 1e-9, 2.0
    while total(hi) < 1.0:
        hi *= 2.0
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if total(mid) < 1.0 else (lo, mid)
    return math.sqrt(lo * hi)


def graded_spacing(
    n: int, length: float = 1.0, *, first: float | None = None, ratio: float | None = None
) -> tuple[float, ...]:
    """Thicknesses of ``n`` depth cells over ``length`` that grow geometrically from the front
    face: give the first cell (``first``, same units as ``length``) or the ratio of consecutive
    cells (``ratio``; 1 is uniform). The thicknesses sum to ``length``.

    Example::

        graded_spacing(16, 1.0, first=0.02)   # 0.02, 0.0227, ..., 0.137 (ratio ≈ 1.137)
    """
    n = int(n)
    if n < 1 or not length > 0:
        raise ConfigError("graded_spacing needs n >= 1 cells and a positive length")
    if (first is None) == (ratio is None):
        raise ConfigError("graded_spacing needs exactly one of first= or ratio=")
    if n == 1:
        return (float(length),)
    r = _geometric_ratio(float(first) / length, n) if first is not None else float(ratio)
    if not r > 0:
        raise ConfigError(f"ratio must be > 0, got {ratio}")
    w = [r**k for k in range(n)]
    s = sum(w)
    hs = [length * v / s for v in w]
    hs[-1] = length - sum(hs[:-1])
    return tuple(hs)


@dataclass(frozen=True)
class DepthGrid:
    """Non-uniform depth cells of :class:`HeatOperator`, defined independently of the resolution.

    The solver's depth faces are ``z_k = lo + (hi − lo) φ(k / m)``, ``k = 0..m``, with
    ``m = max(1, round(cells_per_domain_cell · nz))`` cells for a domain with ``nz`` depth cells
    and a stretching ``φ: [0, 1] → [0, 1]``, geometric (``growth = q``:
    ``φ(s) = (q^s − 1)/(q − 1)``, consecutive cells grow by ``q^{1/m}``; ``q = 1`` is uniform) or
    piecewise linear through ``knots`` (normalized faces of a reference grid at
    ``s = k / (len(knots) − 1)``). Coarse multiscale levels keep the grading: halving ``nz`` merges
    pairs of cells.

    Example::

        DepthGrid.geometric(first=0.02, cells=24, length=1.0, domain_cells=16)
    """

    growth: float | None = None
    knots: tuple[float, ...] | None = None
    cells_per_domain_cell: float = 1.0

    def __post_init__(self) -> None:
        if (self.growth is None) == (self.knots is None):
            raise ConfigError("DepthGrid needs exactly one of growth= or knots=")
        if self.growth is not None and not float(self.growth) > 0:
            raise ConfigError(f"DepthGrid growth must be > 0, got {self.growth}")
        if self.knots is not None:
            k = tuple(float(v) for v in self.knots)
            if len(k) < 2 or abs(k[0]) > 1e-12 or abs(k[-1] - 1.0) > 1e-9:
                raise ConfigError("DepthGrid knots must run from 0 to 1")
            if any(b <= a for a, b in zip(k, k[1:])):
                raise ConfigError("DepthGrid knots must increase")
            object.__setattr__(self, "knots", k)
        if not float(self.cells_per_domain_cell) > 0:
            raise ConfigError("cells_per_domain_cell must be > 0")

    @staticmethod
    def geometric(
        first: float, cells: int, length: float = 1.0, domain_cells: int | None = None
    ) -> DepthGrid:
        """``cells`` cells over ``length`` growing geometrically from ``first`` at the front face
        (for a domain with ``domain_cells`` depth cells, default ``cells``)."""
        r = _geometric_ratio(float(first) / float(length), int(cells))
        return DepthGrid(
            growth=r ** int(cells), cells_per_domain_cell=int(cells) / int(domain_cells or cells)
        )

    @staticmethod
    def from_spacing(thicknesses: Sequence[float], domain_cells: int | None = None) -> DepthGrid:
        """The cells ``thicknesses`` (front to back) as a stretching (for a domain with
        ``domain_cells`` depth cells, default ``len(thicknesses)``)."""
        hs = [float(h) for h in thicknesses]
        if not hs or not all(math.isfinite(h) and h > 0 for h in hs):
            raise ConfigError(f"depth cell thicknesses must be positive, got {hs}")
        total, acc, knots = sum(hs), 0.0, [0.0]
        for h in hs[:-1]:
            acc += h
            knots.append(acc / total)
        knots.append(1.0)
        return DepthGrid(
            knots=tuple(knots), cells_per_domain_cell=len(hs) / (domain_cells or len(hs))
        )

    def cells(self, nz: int) -> int:
        """Number of solver cells for a domain with ``nz`` depth cells."""
        return max(1, int(round(float(self.cells_per_domain_cell) * int(nz))))

    def faces(self, nz: int, lo: float = 0.0, hi: float = 1.0) -> tuple[float, ...]:
        """The ``cells(nz) + 1`` solver faces on ``[lo, hi]``."""
        m = self.cells(nz)
        if self.growth is not None:
            q = float(self.growth)
            if abs(q - 1.0) < 1e-12:
                phi = [k / m for k in range(m + 1)]
            else:
                phi = [(q ** (k / m) - 1.0) / (q - 1.0) for k in range(m + 1)]
        else:
            kn = self.knots
            nk = len(kn) - 1
            phi = []
            for k in range(m + 1):
                num = k * nk  # s = k / m on the knot grid: index num / m
                i, rem = divmod(num, m)
                if rem == 0 or i >= nk:
                    phi.append(kn[min(i, nk)])
                else:
                    f = rem / m
                    phi.append(kn[i] + f * (kn[i + 1] - kn[i]))
        out = [lo + (hi - lo) * p for p in phi]
        out[0], out[-1] = float(lo), float(hi)
        return tuple(out)

    def spacing(self, nz: int, lo: float = 0.0, hi: float = 1.0) -> tuple[float, ...]:
        """The solver cell thicknesses (front to back)."""
        f = self.faces(nz, lo, hi)
        return tuple(b - a for a, b in zip(f, f[1:]))


def _overlap_matrix(src: Sequence[float], dst: Sequence[float]) -> torch.Tensor:
    """``W[k, j]``: fraction of destination cell ``k`` covered by source cell ``j`` (rows sum to
    1), both given by increasing faces over the same interval (float64)."""
    s = torch.tensor(tuple(src), dtype=torch.float64)
    d = torch.tensor(tuple(dst), dtype=torch.float64)
    lo = torch.maximum(d[:-1, None], s[None, :-1])
    hi = torch.minimum(d[1:, None], s[None, 1:])
    return (hi - lo).clamp_min(0.0) / (d[1:] - d[:-1])[:, None]


# --------------------------------------------------------------------------------------------
# shared operator plumbing
# --------------------------------------------------------------------------------------------
def _obs_steps(obs_frames: Sequence[int] | int | None, n_steps: int) -> tuple[int, ...]:
    if obs_frames is None:
        return tuple(range(1, n_steps + 1))
    if isinstance(obs_frames, int):  # every k-th step
        if obs_frames < 1:
            raise ConfigError("an integer obs_frames is a stride and must be >= 1")
        return tuple(range(obs_frames, n_steps + 1, obs_frames))
    steps = tuple(sorted({int(n) for n in obs_frames}))
    if not steps or steps[0] < 0 or steps[-1] > n_steps:
        raise ConfigError(f"obs_frames must be step indices in [0, {n_steps}], got {obs_frames}")
    return steps


def _static_coefficient(h, name: str) -> float:
    if torch.is_tensor(h):
        if h.numel() == 1:
            return float(h.detach().reshape(()))
        return 0.0
    h = float(h)
    if h < 0:
        raise ConfigError(f"{name} must be >= 0, got {h}")
    return h


class _HeatBase(Operator):
    """Common state of the implicit and explicit heat operators."""

    primary = "alpha"
    homogeneity = None  # the parameter-to-observation map is nonlinear in α
    traceable = False  # N_t × K sweeps in a Python loop (+ the adjoint autograd.Function)

    def __init__(
        self,
        domain: Domain,
        dt: float,
        n_steps: int,
        obs_frames: Sequence[int] | int | None,
        initial,
        bc,
        robin_h,
        face_mode: str,
        field: str,
        front_h=0.0,
    ) -> None:
        super().__init__()
        if domain.ndim < 2:
            raise ConfigError("heat operators need a >= 2-D domain (lateral axes + depth)")
        if face_mode not in FACE_MODES:
            raise ConfigError(f"unknown face_mode {face_mode!r}; use one of {FACE_MODES}")
        self.domain = domain
        self.dt, self.n_steps = float(dt), int(n_steps)
        self.obs_steps = _obs_steps(obs_frames, self.n_steps)
        self._obs_arg = obs_frames
        self.bc = BoundarySpec.parse(
            bc,
            domain.ndim,
            _static_coefficient(robin_h, "robin_h"),
            _static_coefficient(front_h, "front_h"),
        )
        # tensor coefficients (e.g. nn.Parameter) are used at every forward and shared by
        # at_resolution copies; floats live in the static boundary spec
        self.robin_h_tensor = robin_h if torch.is_tensor(robin_h) else None
        self.front_h_tensor = front_h if torch.is_tensor(front_h) else None
        if self.robin_h_tensor is not None and self.bc.kinds[-1] != "robin":
            raise ConfigError("a tensor robin_h needs a 'robin' last axis in bc")
        if self.front_h_tensor is not None and self.bc.periodic(domain.ndim - 1):
            raise ConfigError("front_h needs a non-periodic last (depth) axis")
        self.face_mode = face_mode
        self.primary = field
        self.initial = _resolve_initial(initial)
        # the solver grid (subclasses with non-uniform depth cells change it before _init_T0)
        self.solver_shape: tuple[int, ...] = tuple(domain.shape)
        self.depth_edges: tuple[float, ...] | None = None
        self._depth_W: torch.Tensor | None = None  # (solver cells, domain cells), float64 CPU
        self._depth_cast: dict[tuple, torch.Tensor] = {}
        self._T0: torch.Tensor | None = None
        self._T0_cast: dict[tuple, torch.Tensor] = {}

    def _init_T0(self) -> None:
        """Evaluate a fixed initial condition once on the solver grid. ``T^0`` is kept as a
        float64 CPU tensor (not a buffer: MPS has no float64 and ``.to`` should not round it) and
        cast lazily per (device, dtype). A module or a field-dependent initial condition is
        evaluated at every forward (it may carry learnable parameters)."""
        if self._initial_is_dynamic():
            self._T0 = None
        else:
            self._T0 = self._evaluate_initial(self.domain).detach().to("cpu", torch.float64)
        self._T0_cast = {}

    def _initial_is_dynamic(self) -> bool:
        ic = self.initial
        if isinstance(ic, nn.Module):
            return True
        return isinstance(ic, FlashPulse) and not ic.is_static

    # -- depth cells -------------------------------------------------------------------------
    def _depth_matrix(self, like: torch.Tensor) -> torch.Tensor:
        key = (like.device, like.dtype)
        if key not in self._depth_cast:
            self._depth_cast[key] = self._depth_W.to(device=like.device, dtype=like.dtype)
        return self._depth_cast[key]

    def _to_solver_cells(self, t: torch.Tensor) -> torch.Tensor:
        """A temperature on the domain grid averaged onto the solver's depth cells (heat
        conserving; identity on a uniform depth grid)."""
        if self._depth_W is None:
            return t
        return torch.matmul(t, self._depth_matrix(t).T)

    # -- initial condition -------------------------------------------------------------------
    def _evaluate_initial(self, domain: Domain) -> torch.Tensor:
        ic = self.initial
        if torch.is_tensor(ic):
            t = ic.detach().to(device="cpu", dtype=torch.float64)
            if tuple(t.shape) == self.solver_shape and self.solver_shape != domain.shape:
                return t
            if tuple(t.shape) != domain.shape:
                t = resample(t, domain.shape)
            return self._to_solver_cells(t)
        if not callable(ic):
            raise ConfigError(f"cannot use {type(ic).__name__} as an initial condition")
        if self.depth_edges is not None and getattr(ic, "resolves_depth", False):
            t = torch.as_tensor(ic(domain, depth_edges=self.depth_edges))
            if tuple(t.shape) != self.solver_shape:
                raise ShapeError(
                    f"initial condition has shape {tuple(t.shape)}, solver grid is "
                    f"{self.solver_shape}"
                )
            return t
        t = ic(domain)
        t = torch.as_tensor(t)
        if tuple(t.shape) != domain.shape:
            raise ShapeError(
                f"initial condition has shape {tuple(t.shape)}, domain grid is {domain.shape}"
            )
        return self._to_solver_cells(t)

    def initial_state(self, like: torch.Tensor | None = None) -> torch.Tensor:
        """``T^0`` on the operator's (solver) grid (cast to ``like``'s dtype / device; float64 CPU
        otherwise)."""
        if self._T0 is None:
            if isinstance(self.initial, FlashPulse):
                raise ConfigError(
                    "this FlashPulse depends on the diffusivity or on tensors; use "
                    "HeatOperator.initial_state(like, alpha=...) or the forward pass"
                )
            t = self._evaluate_initial(self.domain)
            return t if like is None else t.to(device=like.device, dtype=like.dtype)
        if like is None:
            return self._T0
        key = (like.device, like.dtype)
        if key not in self._T0_cast:
            self._T0_cast[key] = self._T0.to(device=like.device, dtype=like.dtype)
        return self._T0_cast[key]

    # -- Operator API ------------------------------------------------------------------------
    @property
    def spacing(self) -> tuple[float, ...]:
        return self.domain.spacing()

    @property
    def n_obs(self) -> int:
        return len(self.obs_steps)

    @property
    def frame_times(self) -> torch.Tensor:
        """Physical times ``n Δt`` of the observed frames."""
        return torch.tensor(self.obs_steps, dtype=torch.float64) * self.dt

    def output_shape(self, shape: Sequence[int]) -> tuple[int, ...]:
        shape = shape_tuple(shape)
        return (self.n_obs, *shape[:-1])

    def required_fields(self) -> tuple[str, ...]:
        return (self.primary,)

    def _alpha(self, fields: Fields) -> torch.Tensor:
        alpha = self.get_field(fields)
        if tuple(alpha.shape) != self.domain.shape:
            raise ShapeError(
                f"{type(self).__name__} is built for grid {self.domain.shape} but got alpha of "
                f"shape {tuple(alpha.shape)}; use operator.at_resolution(shape)"
            )
        return alpha

    def _init_kwargs(self) -> dict:
        return {
            "dt": self.dt,
            "n_steps": self.n_steps,
            "obs_frames": self._obs_arg,
            "initial": self.initial,
            "bc": self.bc,
            "robin_h": self.robin_h_tensor if self.robin_h_tensor is not None else self.bc.robin_h,
            "front_h": self.front_h_tensor if self.front_h_tensor is not None else self.bc.front_h,
            "face_mode": self.face_mode,
            "field": self.primary,
        }


# --------------------------------------------------------------------------------------------
# the inversion operator
# --------------------------------------------------------------------------------------------
@register("operator", "heat")
class HeatOperator(_HeatBase):
    """NeFTY hard-constrained forward model: diffusivity → observed front-surface frames.

    Implements NeFTY Eq. (7)–(8) (finite-volume ``L(α)``, implicit Euler), Eq. (24) (``K``
    warm-started Jacobi sweeps) or CG, and the discrete adjoint of Eq. (10)–(11) / App. D.3.

    Call: ``HEAT({"alpha": a})`` → frames ``(n_obs, *grid[:-1])``, with optional keyword arguments
    (each may be a differentiable tensor, e.g. a model parameter):

    * ``robin_h=h`` — back-face coefficient (needs a ``"robin"`` last axis in ``bc``);
    * ``front_h=h`` — front-face coefficient (any non-periodic last axis);
      both in the Robin form ``n·(α∇T) = −h T`` of :class:`~nefi.operators.pde.BoundarySpec`
      (``h = h_phys / (ρ c_p)``, solver length / time units), 0-d or of the in-plane shape;
    * ``time_offset=τ`` — time from the start of the flash to frame 0 (needs a
      :class:`FlashPulse` initial condition);
    * ``amplitude=m`` — multiplies the initial temperature: a 0-d tensor or a map of the in-plane
      shape ``grid[:-1]`` (e.g. the lamp's footprint).

    Args:
        domain: physical slab, grid ``(nx, ny, nz)`` (or ``(nx, nz)``); last axis = depth ``z``
            with the observed front surface at ``z = 0``. The field ``alpha`` is given on this
            (uniform) grid.
        dt: time step ``Δt`` (Tab. 5: 0.05; one camera frame).
        n_steps: number of steps ``N_t`` (Tab. 5: 100 frames).
        obs_frames: observed step indices (``0`` = initial state, ``n`` = after ``n`` steps);
            ``None`` = every step ``1..n_steps``; an ``int`` ``k`` = every ``k``-th step.
        initial: initial condition: :class:`GaussianFlash` (default, App. A.5 synthetic),
            :class:`UniformFlash` (PVC), :class:`FlashPulse` (a flash of finite length), a
            registry name/dict, a tensor on the grid (resampled at other resolutions), a callable
            ``domain -> tensor``, or an ``nn.Module`` evaluated at every forward (learnable
            initial conditions receive ``dJ/dT^0 = μ^1``).
        bc: boundary conditions (default periodic lateral + adiabatic z, App. A.5); use
            ``("periodic", "periodic", "robin")`` with ``robin_h`` for the PVC back face.
        robin_h: back-face coefficient ``h`` (App. A.5, homogeneous form): a float, or a tensor
            (e.g. an ``nn.Parameter``, optimized with the field and shared across resolutions).
        solver: ``"jacobi"`` (Eq. 24), ``"chebyshev"`` (Chebyshev-accelerated Jacobi: the accuracy
            of 50 Jacobi sweeps with ≈ 20 iterations at the Tab. 5 time step; opt-in), ``"cg"``
            (Jacobi-preconditioned CG) or ``"line"`` (exact solves along every depth line plus
            lateral block-Jacobi iterations; for cells much thinner than wide, e.g. graded depth
            cells of a plate, where 2–3 iterations suffice).
        inner_iters: Jacobi sweeps / Chebyshev / line iterations ``K`` per step (Tab. 5: 50
            Jacobi).
        cg_tol / cg_max_iter: CG relative tolerance and iteration cap.
        grad_mode: ``"adjoint"`` (Eq. 10–11), ``"autograd"`` (unrolled reference) or
            ``"checkpoint"``.
        face_mode: ``"harmonic"`` (Prop. 1) or ``"arithmetic"`` (ablation).
        field: name of the diffusivity field.
        adjoint_assembly: ``"fused"`` or ``"per_step"`` (see :mod:`.adjoint`).
        substeps: implicit-Euler sub-steps per frame interval (``Δt/substeps`` each). ``1``
            (default) is the paper's scheme (one step per camera frame); larger values reduce the
            first-order time-discretization error of the early post-flash transient at
            proportional cost. A sequence gives one count per frame interval (a shorter sequence
            repeats its last entry), e.g. ``(16, 8, 4, 4, 2)``: short steps right after the
            flash, where the surface temperature changes fastest, and one step per frame later.
        compile: ``torch.compile`` the gradient-free Jacobi sweeps of the adjoint forward /
            backward solves (opt-in, for CUDA servers; see :class:`HeatSolveConfig`).
        compile_mode: ``torch.compile`` mode (e.g. ``"reduce-overhead"``).
        stencil_backend: ``"auto"`` (default; flat padded layout, see
            :mod:`~nefi.operators.pde.stencil`), ``"flat"`` or ``"roll"`` (reference).
        depth_spacing: thicknesses of the solver's depth cells, front to back (summing to the
            domain's depth; any number of cells), or a :class:`DepthGrid`. The field stays on the
            domain's uniform grid and is averaged onto the solver cells (``depth_average``); the
            initial conditions of this module are integrated exactly on them. Coarse multiscale
            levels use the same stretching with proportionally fewer cells.
        depth_grading: instead of ``depth_spacing``: thickness of the solver's front cell (domain
            units); the cells grow geometrically towards the back face
            (:func:`graded_spacing`).
        depth_cells: number of solver depth cells for ``depth_grading`` (default: the domain's).
        depth_average: ``"arithmetic"`` (default) or ``"harmonic"`` overlap average of the field
            onto solver cells that straddle domain cells (cells inside one domain cell take its
            value exactly). Against 64 nested solver cells, a 1:20 defect buried at three depths
            under 16 graded cells is reproduced within 0.2–1.5 % (arithmetic) and 2–4 %
            (harmonic): the harmonic value also insulates the straddling cell laterally, which
            blocks the heat flowing around a finite defect.
        front_h: front-face coefficient ``h_f`` (float or tensor, as ``robin_h``; 0 = adiabatic).
        amplitude: default in-plane amplitude map (see the call arguments; resampled at other
            resolutions).
        readout: ``"cell"`` (default: the front cells, the NeFTY observation ``Π_Γ``) or
            ``"surface"``: the front-face temperature, i.e. the front cell times the ratio of
            the face value to the front-cell average of the homogeneous half-space solution
            started from the same flash layer (:class:`GaussianFlash`, :class:`UniformFlash`,
            :class:`FlashPulse`; diffusivity of the front cells, per pixel). It matters when the
            front cell is not thin compared with the heated layer ``w_t = √(w_0² + 2 α t)``: the
            cell average is low by ``≈ h_0² / (6 w_t²)`` (×1.41 for a 0.2 mm layer in a
            0.31 mm cell, 4 % in a 0.1 mm cell); it is exact for a homogeneous half-space and
            tends to 1 once the layer is much thicker than the front cell.
    """

    fidelity_tag = "implicit-euler"

    def __init__(
        self,
        domain: Domain,
        dt: float = 0.05,
        n_steps: int = 100,
        obs_frames: Sequence[int] | int | None = None,
        initial=None,
        bc: BoundarySpec | str | Sequence[str] | None = None,
        robin_h: float | torch.Tensor = 0.0,
        solver: str = "jacobi",
        inner_iters: int = 50,
        cg_tol: float = 1e-6,
        cg_max_iter: int = 200,
        grad_mode: str = "adjoint",
        face_mode: str = "harmonic",
        field: str = "alpha",
        adjoint_assembly: str = "fused",
        substeps: int | Sequence[int] = 1,
        compile: bool = False,
        compile_mode: str | None = None,
        stencil_backend: str = "auto",
        *,
        depth_spacing: Sequence[float] | DepthGrid | None = None,
        depth_grading: float | None = None,
        depth_cells: int | None = None,
        depth_average: str = "arithmetic",
        front_h: float | torch.Tensor = 0.0,
        amplitude: torch.Tensor | float | None = None,
        readout: str = "cell",
    ) -> None:
        super().__init__(
            domain, dt, n_steps, obs_frames, initial, bc, robin_h, face_mode, field, front_h
        )
        self.substeps = self._parse_substeps(substeps, self.n_steps)
        if solver not in SOLVERS:
            raise ConfigError(f"unknown solver {solver!r}; use one of {SOLVERS}")
        if grad_mode not in GRAD_MODES:
            raise ConfigError(f"unknown grad_mode {grad_mode!r}; use one of {GRAD_MODES}")
        if adjoint_assembly not in ASSEMBLY_MODES:
            raise ConfigError(f"unknown adjoint_assembly {adjoint_assembly!r}")
        if depth_average not in DEPTH_AVERAGES:
            raise ConfigError(f"depth_average must be one of {DEPTH_AVERAGES}")
        if readout not in READOUTS:
            raise ConfigError(f"readout must be one of {READOUTS}, got {readout!r}")
        self.solver, self.inner_iters = solver, int(inner_iters)
        self.cg_tol, self.cg_max_iter = float(cg_tol), int(cg_max_iter)
        self.grad_mode, self.adjoint_assembly = grad_mode, adjoint_assembly
        self.compile, self.compile_mode = bool(compile), compile_mode
        self.stencil_backend = stencil_backend
        self.depth_average, self.readout = depth_average, readout
        self.fidelity_tag = f"implicit-euler-{solver}"
        self.amplitude = amplitude
        if amplitude is not None and not torch.is_tensor(amplitude):
            self.amplitude = float(amplitude)

        # ---- depth cells of the solver ----------------------------------------------------
        self.depth_grid = self._parse_depth(domain, depth_spacing, depth_grading, depth_cells)
        sp = domain.spacing()
        depth_sp = None
        if self.depth_grid is not None:
            if self.bc.periodic(domain.ndim - 1):
                raise ConfigError("non-uniform depth cells need a non-periodic last (depth) axis")
            lo, hi = domain.extent[-1]
            faces = self.depth_grid.faces(domain.shape[-1], lo, hi)
            depth_sp = tuple(b - a for a, b in zip(faces, faces[1:]))
            self.depth_edges = faces
            self.solver_shape = (*domain.shape[:-1], len(depth_sp))
            nz = domain.shape[-1]
            uniform = [lo + (hi - lo) * k / nz for k in range(nz + 1)]
            self._depth_W = _overlap_matrix(uniform, faces)
            sp = (*sp[:-1], (hi - lo) / len(depth_sp))

        m = self.substeps
        if isinstance(m, int):
            dt_sub, n_sub, step_dt = self.dt / m, self.n_steps * m, None
            obs_sub = tuple(n * m for n in self.obs_steps)
            self._frame_step = tuple(n * m for n in range(self.n_steps + 1))
        else:
            step_dt = tuple(self.dt / k for k in m for _ in range(k))
            ends = [0]
            for k in m:
                ends.append(ends[-1] + k)
            self._frame_step = tuple(ends)
            dt_sub, n_sub = step_dt[0], ends[-1]
            obs_sub = tuple(ends[n] for n in self.obs_steps)
        self.solve_config = HeatSolveConfig(
            spacing=sp,
            dt=dt_sub,
            n_steps=n_sub,
            obs_steps=obs_sub,
            bc=self.bc,
            face_mode=self.face_mode,
            solver=self.solver,
            inner_iters=self.inner_iters,
            cg_tol=self.cg_tol,
            cg_max_iter=self.cg_max_iter,
            assembly=self.adjoint_assembly,
            compile=self.compile,
            compile_mode=self.compile_mode,
            stencil_backend=stencil_backend,
            depth_spacing=depth_sp,
            step_dt=step_dt,
        )
        self._init_T0()

    @staticmethod
    def _parse_substeps(substeps, n_frames: int) -> int | tuple[int, ...]:
        """An int, or one sub-step count per frame interval (a shorter sequence repeats its last
        entry; equal counts collapse to an int)."""
        if isinstance(substeps, int | float) and not isinstance(substeps, bool):
            if int(substeps) < 1 or int(substeps) != substeps:
                raise ConfigError(f"substeps must be a positive integer, got {substeps}")
            return int(substeps)
        counts = [int(k) for k in substeps]
        if not counts or any(k < 1 for k in counts):
            raise ConfigError(f"substeps must be positive integers, got {substeps}")
        if len(counts) > n_frames:
            raise ConfigError(
                f"substeps has {len(counts)} entries for {n_frames} frame intervals (n_steps)"
            )
        counts += [counts[-1]] * (n_frames - len(counts))
        return counts[0] if len(set(counts)) == 1 else tuple(counts)

    @staticmethod
    def _parse_depth(domain: Domain, depth_spacing, depth_grading, depth_cells) -> DepthGrid | None:
        nz = domain.shape[-1]
        lo, hi = domain.extent[-1]
        H = hi - lo
        if depth_spacing is not None and depth_grading is not None:
            raise ConfigError("give depth_spacing or depth_grading, not both")
        if isinstance(depth_spacing, DepthGrid):
            if depth_cells is not None:
                raise ConfigError("a DepthGrid sets its own number of cells; drop depth_cells")
            return depth_spacing
        if depth_spacing is not None:
            hs = [float(h) for h in depth_spacing]
            if depth_cells is not None and int(depth_cells) != len(hs):
                raise ConfigError("depth_cells disagrees with the length of depth_spacing")
            total = sum(hs)
            if abs(total - H) > 1e-6 * H:
                raise ConfigError(
                    f"depth_spacing sums to {total:g}; the domain's depth is {H:g} (unitless)"
                )
            return DepthGrid.from_spacing(hs, nz)
        if depth_grading is not None:
            m = int(depth_cells) if depth_cells is not None else nz
            first = float(depth_grading)
            if not 0.0 < first < H:
                raise ConfigError(
                    f"depth_grading is the front cell's thickness and must lie in (0, {H:g})"
                )
            if m < 2:
                raise ConfigError("depth_grading needs at least 2 depth cells")
            return DepthGrid.geometric(first, m, H, nz)
        if depth_cells is not None and int(depth_cells) != nz:
            if int(depth_cells) < 1:
                raise ConfigError("depth_cells must be >= 1")
            return DepthGrid(growth=1.0, cells_per_domain_cell=int(depth_cells) / nz)
        return None

    # -- field and coefficients on the solver grid ----------------------------------------------
    def solver_alpha(self, alpha: torch.Tensor) -> torch.Tensor:
        """The diffusivity on the solver's cells: ``alpha`` itself on a uniform depth grid, else
        the overlap average (``depth_average``) of the domain cells over every solver cell."""
        if self._depth_W is None:
            return alpha
        W = self._depth_matrix(alpha)
        if self.depth_average == "harmonic":
            return 1.0 / torch.matmul(1.0 / alpha, W.T)
        return torch.matmul(alpha, W.T)

    def _coefficient(self, value, default, like: torch.Tensor, name: str):
        h = value if value is not None else default
        if h is None:
            return None
        if name == "robin_h" and self.bc.kinds[-1] != "robin":
            raise ConfigError(
                "robin_h= needs a 'robin' back face: build the operator with "
                "bc=(..., 'robin'), e.g. bc=('neumann', 'neumann', 'robin')"
            )
        if name == "front_h" and self.bc.periodic(self.domain.ndim - 1):
            raise ConfigError("front_h= needs a non-periodic last (depth) axis")
        if not torch.is_tensor(h):
            h = float(h)
            if h < 0:
                raise ConfigError(f"{name} must be >= 0, got {h}")
            return torch.tensor(h, dtype=like.dtype, device=like.device)
        lateral = tuple(self.solver_shape[:-1])
        if h.ndim > 0 and tuple(h.shape) != lateral:
            raise ShapeError(f"{name} must be 0-d or of the in-plane shape {lateral}")
        return h.to(device=like.device)

    def _amplitude_map(self, amp, like: torch.Tensor, resample_ok: bool = False) -> torch.Tensor:
        """``amp`` broadcast over depth; the operator's default map (``resample_ok``) follows
        other lateral resolutions, a call argument must have the in-plane shape."""
        lateral = tuple(self.solver_shape[:-1])
        if not torch.is_tensor(amp):
            return torch.tensor(float(amp), dtype=like.dtype, device=like.device)
        a = amp.to(device=like.device, dtype=like.dtype)
        if a.ndim == 0:
            return a
        if a.ndim != len(lateral) or (tuple(a.shape) != lateral and not resample_ok):
            raise ShapeError(
                f"amplitude must be 0-d or a map of the in-plane shape {lateral}, got "
                f"{tuple(a.shape)}"
            )
        if tuple(a.shape) != lateral:
            a = resample(a, lateral)
        return a[..., None]

    def _start(self, a_s: torch.Tensor, time_offset=None, amplitude=None) -> torch.Tensor:
        """``T^0`` on the solver grid for this call (differentiable in the pulse's tensors, the
        field when the pulse takes its diffusivity, and the amplitude map)."""
        ic = self.initial
        if isinstance(ic, FlashPulse) and (time_offset is not None or not ic.is_static):
            front = a_s[..., 0] if ic.alpha is None else None
            edges = [float(z) - self.domain.extent[-1][0] for z in self._edges()]
            layer = ic.layer(edges, alpha=front, time_offset=time_offset)
            T0 = layer.to(dtype=a_s.dtype, device=a_s.device).expand(self.solver_shape)
        elif time_offset is not None:
            raise ConfigError(
                "time_offset= needs a flash that knows its timing: "
                "initial=nefi.operators.pde.FlashPulse(...)"
            )
        elif isinstance(ic, nn.Module):
            T0 = self._evaluate_initial(self.domain).to(device=a_s.device, dtype=a_s.dtype)
        else:
            T0 = self.initial_state(a_s)
        if amplitude is not None:
            T0 = T0 * self._amplitude_map(amplitude, a_s)
        elif self.amplitude is not None:
            T0 = T0 * self._amplitude_map(self.amplitude, a_s, resample_ok=True)
        return T0

    def _edges(self) -> tuple[float, ...]:
        if self.depth_edges is not None:
            return self.depth_edges
        lo, hi = self.domain.extent[-1]
        nz = self.domain.shape[-1]
        return tuple(lo + (hi - lo) * k / nz for k in range(nz + 1))

    def surface_ratio(self, a_s: torch.Tensor, time_offset=None) -> torch.Tensor:
        """The read-out factors ``(n_obs, *lateral)`` of ``readout="surface"`` for the solver
        diffusivity ``a_s`` (front-face value / front-cell average of the homogeneous
        half-space solution at every frame)."""
        ic = self.initial
        edges = self._edges()
        h0 = edges[1] - edges[0]
        front = a_s[..., 0]
        if isinstance(ic, FlashPulse):
            r = ic.surface_ratio(h0, self.frame_times, alpha=front, time_offset=time_offset)
        elif isinstance(ic, GaussianFlash | UniformFlash):
            r = ic.surface_ratio(h0, self.frame_times, front)
        else:
            raise ConfigError(
                "readout='surface' needs a flash layer of known width: GaussianFlash, "
                "UniformFlash or FlashPulse"
            )
        if r.ndim == 1:  # one factor per frame (a diffusivity given by the pulse)
            r = r.reshape(-1, *([1] * (a_s.ndim - 1)))
        return r.to(dtype=a_s.dtype, device=a_s.device)

    def initial_state(
        self,
        like: torch.Tensor | None = None,
        *,
        alpha: torch.Tensor | None = None,
        time_offset=None,
    ) -> torch.Tensor:
        """``T^0`` on the solver grid (cast to ``like``'s dtype / device). A :class:`FlashPulse`
        that takes the field's diffusivity needs ``alpha`` (on the domain grid)."""
        if alpha is None and time_offset is None:
            return super().initial_state(like)
        if alpha is not None:
            a_s = self.solver_alpha(alpha)
        else:
            if isinstance(self.initial, FlashPulse) and self.initial.alpha is None:
                raise ConfigError("this FlashPulse takes the field's diffusivity: pass alpha=")
            a_s = torch.ones(  # not read: the pulse has its own diffusivity
                self.solver_shape,
                dtype=torch.float64 if like is None else like.dtype,
                device=None if like is None else like.device,
            )
        T0 = self._start(a_s, time_offset)
        return T0 if like is None else T0.to(device=like.device, dtype=like.dtype)

    # -- forward ------------------------------------------------------------------------------
    def forward(
        self,
        fields: Fields,
        *,
        robin_h: float | torch.Tensor | None = None,
        front_h: float | torch.Tensor | None = None,
        time_offset: float | torch.Tensor | None = None,
        amplitude: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        alpha = self._alpha(fields)
        a_s = self.solver_alpha(alpha)
        T0 = self._start(a_s, time_offset, amplitude)
        hb = self._coefficient(robin_h, self.robin_h_tensor, a_s, "robin_h")
        hf = self._coefficient(front_h, self.front_h_tensor, a_s, "front_h")
        frames = implicit_euler_frames(a_s, T0, self.solve_config, self.grad_mode, hb, hf)
        if self.readout == "surface":
            frames = frames * self.surface_ratio(a_s, time_offset)
        return frames

    def simulate(
        self,
        alpha: torch.Tensor,
        T0: torch.Tensor | None = None,
        return_states: bool = False,
        residuals: bool = False,
        **call,
    ) -> dict[str, torch.Tensor | list[float] | None]:
        """Diagnostic forward solve (no gradients).

        Returns a dict with ``frames`` (as :meth:`forward`), ``states`` (``T^1..T^{N_t}`` on the
        solver grid at the frame times, if ``return_states``), ``residuals`` (relative
        linear-solve residual of every implicit step, if ``residuals``) and ``T0``. ``call`` takes
        the keyword arguments of :meth:`forward` (``robin_h``, ``front_h``, ``time_offset``,
        ``amplitude``).
        """
        unknown = set(call) - {"robin_h", "front_h", "time_offset", "amplitude"}
        if unknown:
            raise ConfigError(f"unknown simulate() arguments {sorted(unknown)}")
        with torch.no_grad():
            a_s = self.solver_alpha(alpha)
            if T0 is None:
                T0 = self._start(a_s, call.get("time_offset"), call.get("amplitude"))
            else:
                T0 = T0.to(a_s)
            hb = self._coefficient(call.get("robin_h"), self.robin_h_tensor, a_s, "robin_h")
            hf = self._coefficient(call.get("front_h"), self.front_h_tensor, a_s, "front_h")
            frames, states, res = rollout(
                a_s,
                T0,
                self.solve_config,
                keep_states=return_states,
                residuals=residuals,
                n_steps=self.solve_config.n_steps if return_states else None,
                robin_h=hb,
                front_h=hf,
            )
            if self.readout == "surface":
                frames = frames * self.surface_ratio(a_s, call.get("time_offset"))
        if states is not None and self.substeps != 1:  # the states at the frame times
            states = states[[k - 1 for k in self._frame_step[1:]]]
        return {"frames": frames, "states": states, "residuals": res, "T0": T0}

    def at_resolution(self, shape: Sequence[int]) -> HeatOperator:
        """Same physics (``Δt``, ``N_t``, frames, BCs, solver, depth stretching) on grid ``shape``
        of the same slab; spacing, the solver's depth cells and the initial condition are rebuilt
        (a learnable IC module and tensor coefficients are shared)."""
        shape = shape_tuple(shape)
        if shape == self.domain.shape:
            return self
        return HeatOperator(self.domain.at(shape), **self._init_kwargs())

    def _init_kwargs(self) -> dict:
        kw = super()._init_kwargs()
        kw.update(
            solver=self.solver,
            inner_iters=self.inner_iters,
            cg_tol=self.cg_tol,
            cg_max_iter=self.cg_max_iter,
            grad_mode=self.grad_mode,
            adjoint_assembly=self.adjoint_assembly,
            substeps=self.substeps,
            compile=self.compile,
            compile_mode=self.compile_mode,
            stencil_backend=self.stencil_backend,
            depth_spacing=self.depth_grid,
            depth_average=self.depth_average,
            amplitude=self.amplitude,
            readout=self.readout,
        )
        return kw

    def _substeps_repr(self) -> str:
        m = self.substeps
        if isinstance(m, int):
            return str(m)
        runs: list[str] = []
        k = 0
        while k < len(m):
            j = k
            while j + 1 < len(m) and m[j + 1] == m[k]:
                j += 1
            runs.append(f"{m[k]}x{j - k + 1}" if j > k else str(m[k]))
            k = j + 1
        return "(" + ", ".join(runs) + ")"

    def extra_repr(self) -> str:
        depth = ""
        if self.depth_grid is not None:
            sp = self.solve_config.depth_spacing
            depth = f", depth_cells={len(sp)} ({sp[0]:.3g}..{sp[-1]:.3g})"
        extra = ""
        if self.bc.front_h > 0 or self.front_h_tensor is not None:
            extra += ", front_h"
        if self.readout != "cell":
            extra += f", readout={self.readout}"
        return (
            f"grid={self.domain.shape}, dt={self.dt}, n_steps={self.n_steps}, n_obs={self.n_obs}, "
            f"substeps={self._substeps_repr()}, bc={self.bc.kinds}, "
            f"solver={self.solver}(K={self.inner_iters}), "
            f"grad_mode={self.grad_mode}, face_mode={self.face_mode}{depth}{extra}"
        )


# --------------------------------------------------------------------------------------------
# the independent data simulator (inverse-crime guard, NeFTY App. E.1)
# --------------------------------------------------------------------------------------------
def explicit_substeps(
    dt: float,
    spacing: Sequence[float],
    alpha_max: float,
    min_substeps: int = 10,
    safety: float = 2.0,
) -> int:
    """Substeps per frame, NeFTY App. E.1: ``N_sub = max(10, ⌈Δt/Δt_stable × 2⌉)`` with
    ``Δt_stable = Δx_min² / (2 D α_max)`` (``D`` the spatial dimension).

    Using the smallest spacing makes ``Δt_stable`` a lower bound of the exact anisotropic
    forward-Euler limit ``1 / (2 α_max Σ_d Δ_d⁻²)``, so the scheme is always stable.
    """
    d = len(spacing)
    dt_stable = min(spacing) ** 2 / (2.0 * d * max(float(alpha_max), 1e-30))
    return max(int(min_substeps), int(math.ceil(dt / dt_stable * safety)))


def _pad_axis(x: torch.Tensor, dim: int, mode: str) -> torch.Tensor:
    """One ghost cell on each side of ``dim``: circular (periodic) or replicate (Neumann)."""
    n = x.shape[dim]
    if mode == "periodic":
        lo, hi = x.narrow(dim, n - 1, 1), x.narrow(dim, 0, 1)
    else:  # replicate padding: zero cross-face increment (App. D.2)
        lo, hi = x.narrow(dim, 0, 1), x.narrow(dim, n - 1, 1)
    return torch.cat([lo, x, hi], dim=dim)


@register("operator", "heat_explicit")
class ExplicitHeatSimulator(_HeatBase):
    """Independent explicit (forward-Euler, substepped, float64) heat simulator — data only.

    NeFTY App. E.1 generates synthetic data with an explicit finite-volume engine and adaptive
    substepping so that the reconstruction is not evaluated against its own discretization. This
    simulator deliberately shares no time-stepping or boundary code with :class:`HeatOperator`:
    ghost cells by circular / replicate padding (App. D.2), flux-difference divergence, forward
    Euler with ``N_sub`` substeps per frame (:func:`explicit_substeps`). Its ``fidelity_tag``
    differs from the inversion operator's, which the benchmark protocol checks.

    Args:
        domain / dt / n_steps / obs_frames / initial / bc / robin_h / field: as in
            :class:`HeatOperator` (uniform grid, float coefficients).
        face_mode: ``"harmonic"`` or ``"arithmetic"`` face diffusivity.
        min_substeps: lower bound on substeps per frame (App. E.1: 10).
        substep_safety: factor on ``Δt/Δt_stable`` (App. E.1: 2.0).
        sim_dtype: simulation precision (float64).
        front_h: front-face Robin coefficient (0: adiabatic).
    """

    fidelity_tag = "explicit-substepped-float64"

    def __init__(
        self,
        domain: Domain,
        dt: float = 0.05,
        n_steps: int = 100,
        obs_frames: Sequence[int] | int | None = None,
        initial=None,
        bc: BoundarySpec | str | Sequence[str] | None = None,
        robin_h: float = 0.0,
        face_mode: str = "harmonic",
        min_substeps: int = 10,
        substep_safety: float = 2.0,
        field: str = "alpha",
        sim_dtype: torch.dtype = torch.float64,
        *,
        front_h: float = 0.0,
    ) -> None:
        if torch.is_tensor(robin_h) or torch.is_tensor(front_h):
            raise ConfigError("ExplicitHeatSimulator takes float Robin coefficients")
        super().__init__(
            domain, dt, n_steps, obs_frames, initial, bc, robin_h, face_mode, field, front_h
        )
        self.min_substeps, self.substep_safety = int(min_substeps), float(substep_safety)
        self.sim_dtype = sim_dtype
        self._init_T0()

    def n_substeps(self, alpha: torch.Tensor) -> int:
        return explicit_substeps(
            self.dt, self.spacing, float(alpha.max()), self.min_substeps, self.substep_safety
        )

    def _face_alpha(self, alpha: torch.Tensor) -> list[torch.Tensor]:
        """Face diffusivities on the ``N+1`` faces of every axis (ghost faces included)."""
        faces = []
        for ax in range(alpha.ndim):
            ap = _pad_axis(alpha, ax, self.bc.kinds[ax])
            left, right = ap.narrow(ax, 0, ap.shape[ax] - 1), ap.narrow(ax, 1, ap.shape[ax] - 1)
            if self.face_mode == "harmonic":
                faces.append(2.0 * left * right / (left + right))
            else:
                faces.append(0.5 * (left + right))
        return faces

    def divergence(self, T: torch.Tensor, faces: list[torch.Tensor]) -> torch.Tensor:
        """``∇·(α∇T)`` by flux differences with ghost cells (plus the Robin sinks)."""
        out = torch.zeros_like(T)
        for ax, (a, h) in enumerate(zip(faces, self.spacing)):
            Tp = _pad_axis(T, ax, self.bc.kinds[ax])
            n = Tp.shape[ax]
            flux = a * (Tp.narrow(ax, 1, n - 1) - Tp.narrow(ax, 0, n - 1))  # N+1 faces
            m = flux.shape[ax]
            out = out + (flux.narrow(ax, 1, m - 1) - flux.narrow(ax, 0, m - 1)) / h**2
        if self.bc.has_robin or self.bc.has_front:
            sink = torch.zeros_like(T)
            if self.bc.has_robin:
                sink[..., -1] += self.bc.robin_h / self.spacing[-1]
            if self.bc.has_front:
                sink[..., 0] += self.bc.front_h / self.spacing[-1]
            out = out - sink * T
        return out

    def forward(self, fields: Fields) -> torch.Tensor:
        alpha = self._alpha(fields).detach().to(self.sim_dtype)
        T = self.initial_state(alpha).detach()
        n_sub = self.n_substeps(alpha)
        h = self.dt / n_sub
        faces = self._face_alpha(alpha)
        obs = set(self.obs_steps)
        frames = [T[..., 0]] if 0 in obs else []
        with torch.no_grad():
            for n in range(1, max(self.obs_steps) + 1):
                for _ in range(n_sub):
                    T = T + h * self.divergence(T, faces)
                if n in obs:
                    frames.append(T[..., 0])
        return torch.stack(frames)

    def at_resolution(self, shape: Sequence[int]) -> ExplicitHeatSimulator:
        shape = shape_tuple(shape)
        if shape == self.domain.shape:
            return self
        return ExplicitHeatSimulator(
            self.domain.at(shape),
            min_substeps=self.min_substeps,
            substep_safety=self.substep_safety,
            sim_dtype=self.sim_dtype,
            **self._init_kwargs(),
        )

    def extra_repr(self) -> str:
        return (
            f"grid={self.domain.shape}, dt={self.dt}, n_steps={self.n_steps}, "
            f"bc={self.bc.kinds}, face_mode={self.face_mode}, dtype={self.sim_dtype}"
        )
