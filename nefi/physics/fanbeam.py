"""Differentiable 2-D fan-beam X-ray transform for a flat detector (ray-driven, ``grid_sample``).

Geometry (lengths in the unit of the domain, mm in the examples). The rotation axis passes
through the centre of the reconstruction grid. In array coordinates ``r = (r0, r1)`` (``r0``
along axis 0, the rows; ``r1`` along axis 1, the columns; origin at the grid centre) the view at
angle ``θ`` has::

    a(θ) = (cos θ, sin θ)                    central ray (source -> detector)
    b(θ) = (-sin θ, cos θ)                   detector axis (increasing element index)
    source       S   = -fod · a
    element k    P_k = (fdd - fod) · a + u_k · (cos τ · b + sin τ · a)
                 u_k = (k - (n_det - 1) / 2) · det_pitch + det_shift

with ``θ = angle + angle_offset`` and the in-plane detector tilt ``τ = det_tilt``. At ``θ = 0``
the source faces row 0, the detector lies beyond the last row and element 0 sits at the column-0
end; increasing ``θ`` turns the source from the row-0 side towards the column-0 side, i.e.
counter-clockwise in an image displayed with row 0 at the top (the object turns clockwise
relative to the scanner).

Each measurement is the line integral of ``μ`` along the ray ``S -> P_k``: the ray is sampled
every ``step`` pixels along the chord of the grid's circumscribed circle, ``μ`` is interpolated
bilinearly (``F.grid_sample``, zero outside the grid; a ray-driven projector in the spirit of
Joseph 1982, *IEEE Trans. Med. Imaging* 1:192) and the samples are summed times the physical
step. ``rays_per_bin`` sub-rays spread evenly across an element are averaged (a strip integral).
All views go through one batched ``grid_sample`` call (split into chunks of views for large
problems); the operator is linear in ``μ``, differentiable in ``μ`` and in the calibration, and
autograd gives its exact adjoint (:meth:`FanBeamOperator.adjoint`).

Calibration (all differentiable): ``det_shift`` (shift of the detector along its axis; a rotation
axis that misses the central ray by ``c`` along ``b`` acts, to first order, as
``det_shift = -c · fdd / fod``), ``angle_offset`` (added to every view angle, radians) and
``det_tilt`` (in-plane rotation of the detector about its centre, radians). They are fixed numbers
by default, trainable ``nn.Parameter`` s when named in ``calibrate`` (nefi's solver then fits them
together with the field, at every curriculum resolution), or tensors passed per call, e.g. the
bounded parameters of a model file: ``FANBEAM({"mu": mu}, det_shift=p["shift_mm"])``.

:func:`fbp` is classical filtered back-projection for a flat detector and a full 360° scan
(Kak & Slaney 1988, *Principles of Computerized Tomographic Imaging*, §3.4.2): cosine weighting
on the detector rescaled to the rotation axis, the ramp filter (Eq. 61-62 of §3.3) and
distance-weighted back-projection.

Example::

    import torch, nefi
    from nefi.physics.fanbeam import FanBeamOperator
    dom = nefi.Domain.from_spacing((64, 64), 0.5)                   # 32 mm field, 0.5 mm pixels
    op = FanBeamOperator(dom, angles_deg=range(0, 360, 3), fod=110.0, fdd=300.0,
                         n_det=96, det_pitch=1.0)
    sino = op({"mu": torch.rand(64, 64)})                            # (120, 96) line integrals
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..domain import Domain
from ..errors import ConfigError, OperatorError, ShapeError
from ..operators.base import Fields, Operator
from ..registry import register
from ..utils.tensor import shape_tuple

__all__ = [
    "CALIBRATION",
    "FanBeamOperator",
    "disc_projection",
    "fbp",
    "ray_geometry",
]

#: calibration parameters of the fan-beam geometry (call keywords and ``calibrate`` names)
CALIBRATION: tuple[str, ...] = ("det_shift", "angle_offset", "det_tilt")
#: sample points per ``grid_sample`` call before the views are split into chunks
MAX_POINTS = 1 << 24
#: largest sampling grid (points) kept in the cache for fixed calibration values
MAX_CACHED_POINTS = 1 << 26


def _angles(angles: Any, angles_deg: Any) -> torch.Tensor:
    if (angles is None) == (angles_deg is None):
        raise ConfigError("give exactly one of angles (radians) or angles_deg (degrees)")
    if angles_deg is not None:
        a = torch.as_tensor(list(angles_deg) if not torch.is_tensor(angles_deg) else angles_deg)
        a = a.to(torch.float64) * (math.pi / 180.0)
    else:
        a = torch.as_tensor(list(angles) if not torch.is_tensor(angles) else angles)
        a = a.to(torch.float64)
    a = a.detach().cpu().reshape(-1).clone()
    if a.numel() == 0:
        raise ConfigError("the fan-beam operator needs at least one view angle")
    return a


def _scalar(v: Any, device, dtype) -> torch.Tensor:
    """A 0-d tensor on ``device`` / ``dtype`` (differentiable when ``v`` is)."""
    if torch.is_tensor(v):
        if v.numel() != 1:
            raise ShapeError(f"calibration values are scalars, got shape {tuple(v.shape)}")
        return v.reshape(()).to(device=device, dtype=dtype)
    return torch.tensor(float(v), device=device, dtype=dtype)


def ray_geometry(
    angles: torch.Tensor,
    n_det: int,
    det_pitch: float,
    fod: float,
    fdd: float,
    *,
    det_shift: Any = 0.0,
    angle_offset: Any = 0.0,
    det_tilt: Any = 0.0,
    rays_per_bin: int = 1,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sources and unit directions of every ray, relative to the rotation axis.

    Args:
        angles: view angles (radians), shape ``(V,)``.
        n_det, det_pitch: detector elements and their pitch.
        fod, fdd: focus-to-object (rotation axis) and focus-to-detector distances.
        det_shift, angle_offset, det_tilt: calibration (numbers or 0-d tensors, see the module
            docstring); tensors keep their gradients.
        rays_per_bin: sub-rays per element, evenly spread across its width.

    Returns:
        ``(S, e)``: sources ``(V, 1, 2)`` and unit directions ``(V, n_det · rays_per_bin, 2)`` in
        array coordinates ``(r0, r1)``; sub-rays of element ``k`` are ``k·r … k·r + r − 1``.
    """
    th = angles.to(device=device, dtype=dtype) + _scalar(angle_offset, device, dtype)
    c, s = torch.cos(th), torch.sin(th)
    a = torch.stack([c, s], -1)  # (V, 2) central ray
    b = torch.stack([-s, c], -1)  # (V, 2) detector axis
    r = int(rays_per_bin)
    k = torch.arange(int(n_det) * r, device=device, dtype=dtype)
    u = ((k + 0.5) / r - 0.5 * int(n_det)) * float(det_pitch) + _scalar(det_shift, device, dtype)
    tilt = _scalar(det_tilt, device, dtype)
    axis = torch.cos(tilt) * b + torch.sin(tilt) * a  # (V, 2) tilted detector line
    src = -float(fod) * a  # (V, 2)
    det = (float(fdd) - float(fod)) * a[:, None, :] + u[None, :, None] * axis[:, None, :]
    d = det - src[:, None, :]
    return src[:, None, :], d / torch.linalg.vector_norm(d, dim=-1, keepdim=True)


def _n_samples(radius: float, step: float) -> int:
    return int(math.ceil(2.0 * radius / step)) + 1


def _sample_grid(
    src: torch.Tensor, e: torch.Tensor, radius: float, step: float, half: tuple[float, float]
) -> torch.Tensor:
    """``grid_sample`` coordinates ``(1, V·R, M, 2)`` of ``M`` points per ray, ``step`` apart and
    centred on the ray's closest approach to the rotation axis (covering the chord of the circle
    of ``radius``); ``half`` = half-extents of the grid along (axis 0, axis 1)."""
    m = _n_samples(radius, step)
    t_star = -(src * e).sum(-1, keepdim=True)  # (V, R, 1)
    offs = (torch.arange(m, device=e.device, dtype=e.dtype) - 0.5 * (m - 1)) * step
    pts = src[..., None, :] + (t_star + offs)[..., None] * e[..., None, :]  # (V, R, M, 2)
    grid = torch.stack([pts[..., 1] / half[1], pts[..., 0] / half[0]], -1)  # (x = axis 1, y)
    return grid.reshape(1, -1, m, 2)


@register("operator", "fanbeam")
class FanBeamOperator(Operator):
    """2-D fan-beam X-ray transform, flat detector: ``μ (n, n) -> line integrals (V, n_det)``.

    Args:
        domain: 2-D grid of the attenuation field (physical extent in the length unit of the
            geometry, e.g. mm); the rotation axis passes through its centre.
        angles: view angles in radians, or ``angles_deg`` in degrees (exactly one).
        fod: focus (source) to object (rotation axis) distance.
        fdd: focus to detector distance (``fdd > fod``).
        n_det: number of detector elements.
        det_pitch: element pitch in the detector plane.
        field: name of the attenuation field.
        step: ray sampling step in pixels (of the smaller spacing); 0.5 by default.
        rays_per_bin: sub-rays averaged across each element (1 = the central ray).
        det_shift, angle_offset, det_tilt: calibration (module docstring); fixed numbers unless
            named in ``calibrate``.
        calibrate: calibration names to make trainable ``nn.Parameter`` s (shared by
            :meth:`at_resolution`).

    The output shape is ``(V, n_det)`` at every resolution (:meth:`output_shape`): the detector
    is part of the instrument, so a coarse curriculum stage projects a coarse field with the
    same rays. Leading batch axes of the field are kept.
    """

    homogeneity = 1.0
    batchable = True  # (*batch, n0, n1) -> (*batch, V, n_det)

    def __init__(
        self,
        domain: Domain,
        angles: Sequence[float] | torch.Tensor | None = None,
        fod: float = 1.0,
        fdd: float = 2.0,
        n_det: int | None = None,
        det_pitch: float | None = None,
        *,
        angles_deg: Sequence[float] | torch.Tensor | None = None,
        field: str = "mu",
        step: float = 0.5,
        rays_per_bin: int = 1,
        det_shift: float = 0.0,
        angle_offset: float = 0.0,
        det_tilt: float = 0.0,
        calibrate: Sequence[str] = (),
    ) -> None:
        super().__init__()
        if domain.ndim != 2:
            raise OperatorError(f"FanBeamOperator needs a 2-D grid, got shape {domain.shape}")
        self.domain = domain
        self.primary = field
        self.angles = _angles(angles, angles_deg)  # host float64 (trigonometry only)
        self.fod, self.fdd = float(fod), float(fdd)
        if not (self.fod > 0 and self.fdd > self.fod):
            raise ConfigError(f"need 0 < fod < fdd, got fod={fod}, fdd={fdd}")
        n_det = int(domain.shape[1]) if n_det is None else int(n_det)
        if n_det < 1:
            raise ConfigError(f"n_det must be >= 1, got {n_det}")
        self.n_det = n_det
        if det_pitch is None:  # elements as wide as a pixel, magnified to the detector
            det_pitch = domain.spacing()[1] * self.fdd / self.fod
        self.det_pitch = float(det_pitch)
        if not self.det_pitch > 0:
            raise ConfigError(f"det_pitch must be positive, got {det_pitch}")
        self.step = float(step)
        if not self.step > 0:
            raise ConfigError(f"step must be positive, got {step}")
        self.rays_per_bin = int(rays_per_bin)
        if self.rays_per_bin < 1:
            raise ConfigError(f"rays_per_bin must be >= 1, got {rays_per_bin}")
        unknown = [c for c in calibrate if c not in CALIBRATION]
        if unknown:
            raise ConfigError(f"unknown calibration names {unknown}; known: {CALIBRATION}")
        values = {"det_shift": det_shift, "angle_offset": angle_offset, "det_tilt": det_tilt}
        for name in CALIBRATION:
            prm = nn.Parameter(
                torch.tensor(float(values[name]), dtype=torch.float32),
                requires_grad=name in tuple(calibrate),
            )
            self.register_parameter(name, prm)
        self.fidelity_tag = f"fanbeam-{domain.shape[0]}px-{self.step:g}step-{self.rays_per_bin}rpb"
        self._cache: dict[tuple, torch.Tensor] = {}
        self._res: dict[tuple[int, ...], FanBeamOperator] = {}

    # ---- geometry -----------------------------------------------------------------------
    @property
    def n_views(self) -> int:
        return int(self.angles.numel())

    @property
    def pixel(self) -> float:
        """Smaller grid spacing (the unit of ``step``)."""
        return float(min(self.domain.spacing()))

    @property
    def half_extent(self) -> tuple[float, float]:
        s0, s1 = self.domain.size
        return 0.5 * s0, 0.5 * s1

    @property
    def radius(self) -> float:
        """Radius of the circle circumscribing the grid (the sampled chord of every ray)."""
        h0, h1 = self.half_extent
        return math.hypot(h0, h1)

    @property
    def n_samples(self) -> int:
        """Samples per ray."""
        return _n_samples(self.radius, self.step * self.pixel)

    @property
    def magnification(self) -> float:
        return self.fdd / self.fod

    def calibration(self) -> dict[str, float]:
        """Current calibration values (natural units: length, radians, radians)."""
        return {name: float(getattr(self, name).detach()) for name in CALIBRATION}

    def output_shape(self, shape: Sequence[int]) -> tuple[int, ...]:
        return (self.n_views, self.n_det)

    def at_resolution(self, shape: Sequence[int]) -> FanBeamOperator:
        shape = shape_tuple(shape)
        if shape == tuple(self.domain.shape):
            return self
        if shape not in self._res:
            op = FanBeamOperator(
                self.domain.at(shape),
                self.angles,
                self.fod,
                self.fdd,
                self.n_det,
                self.det_pitch,
                field=self.primary,
                step=self.step,
                rays_per_bin=self.rays_per_bin,
            )
            for name in CALIBRATION:  # shared (trainable or fixed) calibration parameters
                setattr(op, name, getattr(self, name))
            op.fidelity_tag = self.fidelity_tag
            self._res[shape] = op
        return self._res[shape]

    # ---- projection ---------------------------------------------------------------------
    def _calib(self, overrides: Mapping[str, Any], device, dtype) -> dict[str, torch.Tensor]:
        out = {}
        for name in CALIBRATION:
            v = overrides.get(name)
            out[name] = _scalar(getattr(self, name) if v is None else v, device, dtype)
        return out

    def _grid(self, calib: Mapping[str, torch.Tensor], device, dtype) -> torch.Tensor:
        """Sampling grid ``(1, V·n_det·r, M, 2)``; cached when the calibration is fixed."""
        fixed = not any(v.requires_grad for v in calib.values())
        key = (str(device), str(dtype), *(float(v.detach()) for v in calib.values()))
        if fixed and key in self._cache:
            return self._cache[key]
        src, e = ray_geometry(
            self.angles,
            self.n_det,
            self.det_pitch,
            self.fod,
            self.fdd,
            rays_per_bin=self.rays_per_bin,
            device=device,
            dtype=dtype,
            **calib,
        )
        grid = _sample_grid(src, e, self.radius, self.step * self.pixel, self.half_extent)
        if fixed and grid.numel() // 2 <= MAX_CACHED_POINTS:
            if len(self._cache) >= 4:
                self._cache.clear()
            self._cache[key] = grid
        return grid

    def forward(
        self,
        fields: Fields,
        *,
        det_shift: Any = None,
        angle_offset: Any = None,
        det_tilt: Any = None,
    ) -> torch.Tensor:
        """Line integrals ``(*batch, V, n_det)`` of the field (in field units × length).

        ``det_shift`` / ``angle_offset`` / ``det_tilt`` (numbers or 0-d tensors) replace the
        stored calibration for this call; tensors keep their gradients.
        """
        x = self.get_field(fields)
        n0, n1 = self.domain.shape
        if tuple(x.shape[-2:]) != (n0, n1):
            raise ShapeError(
                f"FanBeamOperator built for a {n0}x{n1} grid got a field of shape "
                f"{tuple(x.shape)}; use at_resolution()"
            )
        if not x.is_floating_point():
            x = x.to(torch.get_default_dtype())
        batch = tuple(x.shape[:-2])
        xb = x.reshape(-1, 1, n0, n1)
        overrides = {"det_shift": det_shift, "angle_offset": angle_offset, "det_tilt": det_tilt}
        calib = self._calib(overrides, x.device, x.dtype)
        grid = self._grid(calib, x.device, x.dtype)
        rays, m = grid.shape[1], grid.shape[2]
        chunk = max(1, MAX_POINTS // max(1, m * xb.shape[0]))
        per_view = self.n_det * self.rays_per_bin
        chunk = max(per_view, (chunk // per_view) * per_view)  # whole views per call
        h = self.step * self.pixel
        outs = []
        for lo in range(0, rays, chunk):
            g = grid[:, lo : lo + chunk].expand(xb.shape[0], -1, -1, -1)
            vals = F.grid_sample(xb, g, mode="bilinear", padding_mode="zeros", align_corners=False)
            outs.append(vals[:, 0].sum(-1) * h)  # (B, rays in chunk)
        line = torch.cat(outs, dim=1).reshape(xb.shape[0], self.n_views, self.n_det, -1)
        return line.mean(-1).reshape(*batch, self.n_views, self.n_det)

    # ---- adjoint-type maps ----------------------------------------------------------------
    def adjoint(self, sinogram: torch.Tensor) -> torch.Tensor:
        """Exact adjoint ``Aᵀ y`` of this discretization (autograd VJP; the operator is linear)."""
        n0, n1 = self.domain.shape
        x = torch.zeros(n0, n1, device=sinogram.device, dtype=sinogram.dtype, requires_grad=True)
        with torch.enable_grad():
            y = self({self.primary: x})
            (g,) = torch.autograd.grad(y, x, grad_outputs=sinogram)
        return g.detach()

    def fbp(self, sinogram: torch.Tensor, filter: str = "ramp") -> torch.Tensor:
        """Filtered back-projection (:func:`fbp`) onto this operator's grid and geometry."""
        cal = self.calibration()
        if abs(cal["det_tilt"]) > 0:
            raise ConfigError("fbp does not model a tilted detector (det_tilt must be 0)")
        return fbp(
            sinogram,
            self.angles + cal["angle_offset"],
            self.domain,
            self.fod,
            self.fdd,
            self.det_pitch,
            det_shift=cal["det_shift"],
            filter=filter,
        )

    def extra_repr(self) -> str:
        return (
            f"grid={self.domain.shape}, views={self.n_views}, n_det={self.n_det}, "
            f"pitch={self.det_pitch:g}, fod={self.fod:g}, fdd={self.fdd:g}, step={self.step:g}px, "
            f"rays_per_bin={self.rays_per_bin}"
        )


# --------------------------------------------------------------------------------------------
# filtered back-projection (flat detector, full scan)
# --------------------------------------------------------------------------------------------
_WINDOWS = ("ramp", "shepp-logan", "cosine", "hann")


def _ramp(sino: torch.Tensor, window: str) -> torch.Tensor:
    """Kak-Slaney discrete ramp at unit spacing (``h(0) = 1/4``, ``h(odd n) = −1/(π n)²``),
    zero-padded linear convolution along the last axis, optionally apodized."""
    if window not in _WINDOWS:
        raise ConfigError(f"unknown FBP filter {window!r}; known: {_WINDOWS}")
    n = sino.shape[-1]
    size = 1 << int(math.ceil(math.log2(max(64, 2 * n))))
    k = torch.arange(size, dtype=torch.float64)
    off = torch.where(k <= size // 2, k, k - size)
    h = torch.zeros(size, dtype=torch.float64)
    h[0] = 0.25
    odd = (off.abs() % 2) == 1
    h[odd] = -1.0 / (math.pi**2 * off[odd] ** 2)
    resp = torch.fft.rfft(h).real
    f = torch.fft.rfftfreq(size, dtype=torch.float64)
    if window == "shepp-logan":
        resp = resp * torch.special.sinc(f)
    elif window == "cosine":
        resp = resp * torch.cos(math.pi * f)
    elif window == "hann":
        resp = resp * 0.5 * (1.0 + torch.cos(2.0 * math.pi * f))
    spec = torch.fft.rfft(sino, n=size, dim=-1)
    out = torch.fft.irfft(spec * resp.to(device=sino.device, dtype=sino.dtype), n=size, dim=-1)
    return out[..., :n]


def fbp(
    sinogram: torch.Tensor,
    angles: torch.Tensor | Sequence[float],
    domain: Domain,
    fod: float,
    fdd: float,
    det_pitch: float,
    *,
    det_shift: float = 0.0,
    filter: str = "ramp",
) -> torch.Tensor:
    """Fan-beam filtered back-projection for a flat detector (Kak & Slaney 1988, §3.4.2).

    ``f(r) ≈ Δβ Σ_views U⁻² Q(s'(r))`` with ``U = (fod + r·a) / fod``, the ray coordinate
    ``s' = fod (r·b) / (fod + r·a)`` on the detector rescaled to the rotation axis
    (``s = u · fod / fdd``), ``Q = (h ⊛ R') / (2 Δs)`` and
    ``R'(s) = R(s) · fod / sqrt(fod² + s²)``.
    Assumes views spread uniformly over 360° (``Δβ = 2π / V``); other scans need redundancy
    weights and come out approximate.

    Args:
        sinogram: ``(V, n_det)`` line integrals (the operator's output convention).
        angles: view angles (radians).
        domain: output grid (rotation axis at its centre).
        fod, fdd, det_pitch, det_shift: geometry as in :class:`FanBeamOperator`.
        filter: ``"ramp"``, ``"shepp-logan"``, ``"cosine"`` or ``"hann"``.

    Returns:
        The ``domain.shape`` reconstruction (field units).
    """
    sino = torch.as_tensor(sinogram)
    if sino.ndim != 2:
        raise ShapeError(f"fbp expects a (n_views, n_det) sinogram, got {tuple(sino.shape)}")
    if not sino.is_floating_point():
        sino = sino.to(torch.get_default_dtype())
    v, n_det = sino.shape
    ang = torch.as_tensor(angles, dtype=torch.float64).reshape(-1).cpu()
    if ang.numel() != v:
        raise ShapeError(f"{ang.numel()} angles for a sinogram with {v} views")
    dev, dt = sino.device, sino.dtype
    mag = float(fod) / float(fdd)
    ds = float(det_pitch) * mag  # element pitch on the axis plane
    s = (torch.arange(n_det, dtype=torch.float64) - 0.5 * (n_det - 1)) * ds + det_shift * mag
    weighted = sino * (fod / torch.sqrt(fod**2 + s**2)).to(dev, dt)
    q = _ramp(weighted, filter) / (2.0 * ds)
    coords = domain.physical_coords(dtype=torch.float64)
    centre = torch.tensor([0.5 * (lo + hi) for lo, hi in domain.extent], dtype=torch.float64)
    r = coords - centre  # (n0, n1, 2) relative to the rotation axis
    c, sn = torch.cos(ang), torch.sin(ang)
    ra = c[:, None, None] * r[..., 0] + sn[:, None, None] * r[..., 1]  # (V, n0, n1)
    rb = -sn[:, None, None] * r[..., 0] + c[:, None, None] * r[..., 1]
    dist = fod + ra
    sp = fod * rb / dist
    k = (sp - det_shift * mag) / ds + 0.5 * (n_det - 1)  # fractional element index
    xg = (2.0 * k + 1.0) / n_det - 1.0
    grid = torch.stack([xg, torch.zeros_like(xg)], -1).to(dev, dt)  # (V, n0, n1, 2)
    vals = F.grid_sample(
        q.reshape(v, 1, 1, n_det), grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )[:, 0]
    weight = ((fod / dist) ** 2).to(dev, dt)
    return (vals * weight).sum(0) * (2.0 * math.pi / v)


def disc_projection(
    radius: float,
    value: float,
    n_det: int,
    det_pitch: float,
    fod: float,
    fdd: float,
    det_shift: float = 0.0,
) -> torch.Tensor:
    """Exact line integrals ``(n_det,)`` of a centred uniform disc (same for every view):
    ``2 μ sqrt(R² − ρ²)`` with the ray's distance ``ρ = fod · |u| / sqrt(fdd² + u²)`` from the
    rotation axis (a known-answer test of the geometry)."""
    u = (torch.arange(n_det, dtype=torch.float64) - 0.5 * (n_det - 1)) * det_pitch + det_shift
    rho = fod * u.abs() / torch.sqrt(fdd**2 + u**2)
    return 2.0 * value * torch.sqrt((radius**2 - rho**2).clamp_min(0.0))
