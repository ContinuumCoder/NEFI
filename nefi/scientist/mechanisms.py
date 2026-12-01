"""Tested building blocks for model files: ``from nefi.scientist.mechanisms import ...``.

A model file composes the physics of its hypothesis from these blocks instead of re-deriving the
code; the hypothesis — which mechanisms, in which order, with which brackets — stays the
author's. Every block is a differentiable torch function: tensors stay on the device and dtype of
their input, and parameters may be numbers or the 0-d tensors of ``p`` (so nefi estimates them).

===============================================  ===================================================
block                                            physics and parameters
===============================================  ===================================================
``affine_response(y, gain, offset)``             detector response ``gain·y + offset`` (gain per
                                                 unit of signal, dark level in data units; both may
                                                 be maps that broadcast against ``y``)
``bounded_polynomial(y, coeffs, order, scale)``  smooth nonlinear response
                                                 ``y + scale·Σ_k c_k (y/scale)^k``, ``k = 2 …
                                                 order``, the normalized signal clipped to ±2 so a
                                                 wandering iterate cannot blow up (beam hardening in
                                                 line-integral data, mild detector nonlinearity);
                                                 ``c_k`` are dimensionless, ``scale`` a fixed signal
                                                 level
``per_slice_drift(y, coeffs, axis, basis)``      slow drift along projections / frames with few
                                                 coefficients: ``y·(1 + Σ_k c_k φ_k(s))`` (``mode=
                                                 "gain"``) or ``y + Σ_k c_k φ_k(s)`` (``"offset"``);
                                                 ``φ_k`` Legendre polynomials (``basis="poly"``) or
                                                 cos/sin pairs over the record (``"fourier"``)
``separable_gaussian_blur(x, sigma, padding)``   Gaussian point-spread function, detector or focal-
                                                 spot blur, partial coherence; ``sigma`` in pixels
                                                 (one value, or one per axis)
``scatter_kernel(y, amplitude, width)``          scatter, glare or stray light: ``y + amplitude·
                                                 (G_width ∗ y)`` with a wide normalized Gaussian
``support_mask(x, radius_or_mask)``              the unknown vanishes outside a disc / ball of
                                                 ``radius`` pixels around the grid centre, or
                                                 outside a given mask
``saturation(y, level, knee)``                   soft clipping at the full-well / ADC level: linear
                                                 well below ``level``, flat above, a knee of width
                                                 ``knee`` (data units) between
``beer_lambert(path, I0, dark)``                 transmission: ``dark + I0·exp(−path)``
``affine_noise(level, a, b)``,                   σ per entry of the signal-dependent ``NOISE``
``poisson_gaussian_noise(level, gain, read)``    dicts; ``*_from_levels(by_level)`` read their
                                                 numbers off ``noise.by_level`` of ``inspect_data``
``data_stat(stat, per, axis, edges, index)``     a statistic of the measurement per slice (mean,
                                                 median, min, max over a region), a constant that
                                                 follows the recording: the open-beam level of
                                                 every projection off bins that see no object
===============================================  ===================================================

``drift_basis(n, k, basis)`` is the basis of :func:`per_slice_drift`; the residual screening
(:mod:`nefi.scientist.screening`) reports drift coefficients in the same basis, so they can serve
as initial values and brackets.

Example (a model file)::

    import torch
    from nefi.scientist.mechanisms import affine_response, separable_gaussian_blur

    PARAMS = {"sigma": {"init": 2.0, "min": 0.3, "max": 5.0, "log": True},
              "offset": {"init": 0.0, "min": -0.5, "max": 0.5}}

    def forward(x, p):
        return affine_response(separable_gaussian_blur(x, p["sigma"]), 1.0, p["offset"])
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from . import data_context as _data_context

#: padding modes of the convolutions (``"zeros"`` treats the outside as dark)
PADDINGS: tuple[str, ...] = ("replicate", "reflect", "zeros", "circular")
_TORCH_PAD = frozenset(PADDINGS)
#: kernels longer than this are applied with FFTs (scatter halos)
FFT_TAPS = 64
#: drift bases of :func:`per_slice_drift`
DRIFT_BASES: tuple[str, ...] = ("poly", "fourier")


# =============================================================================================
# helpers
# =============================================================================================
def _real_dtype(t: torch.Tensor) -> torch.dtype:
    if t.is_complex():
        return t.real.dtype
    return t.dtype if t.is_floating_point() else torch.get_default_dtype()


def _value(v: Any, like: torch.Tensor) -> torch.Tensor:
    """``v`` (number, sequence or tensor) as a real tensor on the device of ``like``."""
    if torch.is_tensor(v):
        return v.to(device=like.device, dtype=_real_dtype(like))
    return torch.as_tensor(v, device=like.device, dtype=_real_dtype(like))


def _coefficients(coeffs: Any, like: torch.Tensor) -> torch.Tensor:
    """A 1-D coefficient tensor from a sequence of numbers / 0-d tensors or a tensor."""
    if torch.is_tensor(coeffs):
        c = coeffs.to(device=like.device, dtype=_real_dtype(like))
    elif isinstance(coeffs, Sequence) and not isinstance(coeffs, str):
        c = torch.stack([_value(v, like).reshape(()) for v in coeffs]) if coeffs else None
        if c is None:
            return torch.zeros(0, device=like.device, dtype=_real_dtype(like))
    else:
        c = _value(coeffs, like)
    return c.reshape(-1)


def _axes(ndim: int, axes: int | Sequence[int] | None) -> tuple[int, ...]:
    if axes is None:
        return tuple(range(ndim))
    if isinstance(axes, int):
        axes = (axes,)
    out = tuple(int(a) % ndim for a in axes)
    if len(set(out)) != len(out):
        raise ValueError(f"axes {axes} name an axis twice")
    return out


def _per_axis(v: Any, n: int, what: str) -> list[Any]:
    """One value per blurred axis: a scalar for all, or a sequence of ``n``."""
    if isinstance(v, Sequence) and not isinstance(v, str):
        if len(v) != n:
            raise ValueError(f"{what} has {len(v)} values for {n} axes")
        return list(v)
    if torch.is_tensor(v) and v.ndim == 1 and v.numel() > 1:
        if v.numel() != n:
            raise ValueError(f"{what} has {v.numel()} values for {n} axes")
        return [v[i] for i in range(n)]
    return [v] * n


def _fft_valid_conv(flat: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """The valid part of the convolution of the rows of ``flat`` (B, 1, L) with ``k``."""
    n_in, n_k = flat.shape[-1], k.numel()
    m = n_in + n_k - 1
    out = torch.fft.irfft(torch.fft.rfft(flat, n=m) * torch.fft.rfft(k, n=m), n=m)
    return out[..., n_k - 1 : n_in]


def _pad_last(flat: torch.Tensor, r: int, padding: str) -> torch.Tensor:
    """Pad the last axis by ``r`` on both sides with slicing and concatenation only, so the
    backward pass is deterministic on every device (CUDA's replication-pad backward is not)."""
    if r <= 0:
        return flat
    if padding == "zeros":
        return F.pad(flat, (r, r))
    if padding == "replicate":
        shape = (*flat.shape[:-1], r)
        return torch.cat([flat[..., :1].expand(shape), flat, flat[..., -1:].expand(shape)], -1)
    if padding == "reflect":
        left = flat[..., 1 : r + 1].flip(-1)
        right = flat[..., -r - 1 : -1].flip(-1)
        return torch.cat([left, flat, right], -1)
    return torch.cat([flat[..., -r:], flat, flat[..., :r]], -1)  # circular


def _conv_axis(x: torch.Tensor, k: torch.Tensor, axis: int, padding: str) -> torch.Tensor:
    """Convolve ``x`` along ``axis`` with the odd, symmetric kernel ``k`` (same size output)."""
    if padding not in _TORCH_PAD:
        raise ValueError(f"padding must be one of {PADDINGS}, got {padding!r}")
    r = (k.numel() - 1) // 2
    xm = torch.movedim(x, axis, -1)
    shape = xm.shape
    flat = _pad_last(xm.reshape(-1, 1, shape[-1]), r, padding)
    if k.numel() > FFT_TAPS:
        out = _fft_valid_conv(flat, k)
    else:
        out = F.conv1d(flat, k.flip(0).view(1, 1, -1))
    return torch.movedim(out.reshape(shape), -1, axis)


# =============================================================================================
# response
# =============================================================================================
def affine_response(y: torch.Tensor, gain: Any = 1.0, offset: Any = 0.0) -> torch.Tensor:
    """Linear detector response ``gain·y + offset``.

    Args:
        y: the signal (any shape).
        gain: data units per unit of signal (a number, a 0-d tensor of ``p``, or a map that
            broadcasts against ``y``, e.g. a flat field).
        offset: dark level / background in data units (same forms).

    A global gain on a linear model trades off exactly against the amplitude of the field
    unless the prior fixes the scale; an offset trades off against a constant field.

    Example::

        affine_response(torch.ones(3), 2.0, 0.5)        # tensor([2.5, 2.5, 2.5])
    """
    return y * _value(gain, y) + _value(offset, y)


def bounded_polynomial(
    y: torch.Tensor,
    coeffs: Any,
    order: int | None = None,
    scale: Any = None,
    clip: float | None = 2.0,
) -> torch.Tensor:
    """Smooth nonlinear response ``y + scale·Σ_{k=2..order} c_k·t^k`` with ``t = y / scale``.

    The linear part is left to :func:`affine_response`; this block adds the curvature. The
    coefficients are dimensionless (a few percent is a mild nonlinearity), and the normalized
    signal of the nonlinear terms is clipped to ``±clip`` so an iterate far from the data cannot
    blow up. Typical uses: beam hardening of line-integral data (``order=2`` or ``3`` with
    ``c_2 < 0``: cupping), a slightly nonlinear camera or ADC.

    Args:
        y: the signal.
        coeffs: ``order − 1`` coefficients ``c_2 … c_order`` (numbers or 0-d tensors of ``p``).
        order: highest power (default ``len(coeffs) + 1``).
        scale: a fixed positive signal level that makes ``t`` of order one — the data's typical
            maximum, read off ``inspect_data``. Default: the current maximum of ``|y|``
            (detached), which moves with the iterate; prefer a fixed number.
        clip: bound of ``|t|`` inside the nonlinear terms (``None``: no clipping).

    Example::

        bounded_polynomial(L, [p["bh2"], p["bh3"]], order=3, scale=4.0)
    """
    c = _coefficients(coeffs, y)
    order = int(c.numel() + 1 if order is None else order)
    if order < 2 or c.numel() != order - 1:
        raise ValueError(
            f"bounded_polynomial needs order − 1 coefficients (c_2 … c_order): got "
            f"{c.numel()} for order {order}"
        )
    if scale is None:
        s = y.detach().abs().amax().clamp_min(1e-12).to(_real_dtype(y))
    else:
        s = _value(scale, y)
    t = y / s
    if clip is not None:
        t = t.clamp(-float(clip), float(clip))
    out = y
    for k in range(2, order + 1):
        out = out + s * c[k - 2] * t**k
    return out


def saturation(y: torch.Tensor, level: Any, knee: Any = None, kind: str = "soft") -> torch.Tensor:
    """Soft clipping at the full-well / ADC level.

    ``kind="soft"`` (default): ``level − knee·softplus((level − y) / knee)`` — equal to ``y`` well
    below ``level``, equal to ``level`` well above it, with a smooth knee of width ``knee`` (data
    units) in between. ``kind="tanh"``: ``level·tanh(y / level)`` (a response that bends early;
    ``knee`` is not used).

    Args:
        y: the unsaturated signal.
        level: saturation level in data units.
        knee: width of the transition (default 5 % of ``level``).
        kind: ``"soft"`` or ``"tanh"``.

    Example::

        saturation(torch.tensor([0.1, 1.0, 5.0]), 1.0, 0.02)   # ≈ [0.1, 0.986, 1.0]
    """
    lv = _value(level, y)
    if kind == "tanh":
        return lv * torch.tanh(y / lv)
    if kind != "soft":
        raise ValueError(f"kind must be 'soft' or 'tanh', got {kind!r}")
    k = 0.05 * lv if knee is None else _value(knee, y)
    k = k.clamp_min(1e-12)
    return lv - k * F.softplus((lv - y) / k)


def beer_lambert(path: torch.Tensor, I0: Any, dark: Any = 0.0) -> torch.Tensor:  # noqa: N803
    """Transmitted intensity ``dark + I0·exp(−path)`` (Beer–Lambert).

    Args:
        path: line integrals of the attenuation (dimensionless), e.g. a projector's output.
        I0: unattenuated (open-beam) reading in data units; a map broadcasts (flat field).
        dark: reading without beam (dark level).

    Example::

        beer_lambert(torch.tensor([0.0, 1.0]), 1000.0, 10.0)   # [1010.0, 377.9]
    """
    return _value(dark, path) + _value(I0, path) * torch.exp(-path)


# =============================================================================================
# drift along slices
# =============================================================================================
def drift_basis(
    n: int,
    k: int,
    basis: str = "poly",
    *,
    constant: bool = False,
    device: Any = None,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """The ``(k, n)`` drift basis over ``n`` slices (plus a leading constant row when
    ``constant``).

    ``"poly"``: Legendre polynomials ``P_1 … P_k`` of ``s̃ = 2s/(n − 1) − 1`` (``s̃ = 0`` for one
    slice). ``"fourier"``: ``cos(2π j s/n), sin(2π j s/n)`` for ``j = 1, 2, …`` in that order
    (``k`` odd ends with a cosine); over a full turn of projections this is the projection
    angle.

    Example::

        drift_basis(5, 2, "poly")[1]          # P_2 at s̃ = -1, -0.5, 0, 0.5, 1
    """
    if basis not in DRIFT_BASES:
        raise ValueError(f"basis must be one of {DRIFT_BASES}, got {basis!r}")
    n, k = int(n), int(k)
    if n < 1 or k < 0:
        raise ValueError(f"drift_basis needs n >= 1 slices and k >= 0 terms, got {n}, {k}")
    s = torch.arange(n, device=device, dtype=dtype)
    rows: list[torch.Tensor] = []
    if basis == "poly":
        u = 2.0 * s / (n - 1) - 1.0 if n > 1 else torch.zeros_like(s)
        prev, cur = torch.ones_like(u), u
        for m in range(1, k + 1):
            rows.append(cur)
            prev, cur = cur, ((2 * m + 1) * u * cur - m * prev) / (m + 1)
    else:
        j = 1
        while len(rows) < k:
            ang = 2.0 * math.pi * j * s / n
            rows.append(torch.cos(ang))
            if len(rows) < k:
                rows.append(torch.sin(ang))
            j += 1
    if constant:
        rows.insert(0, torch.ones_like(s))
    if not rows:
        return torch.zeros(0, n, device=device, dtype=dtype)
    return torch.stack(rows)


def per_slice_drift(
    y: torch.Tensor,
    coeffs: Any,
    axis: int = 0,
    basis: str = "poly",
    mode: str = "gain",
) -> torch.Tensor:
    """A slow drift along ``axis`` with few coefficients.

    ``mode="gain"``: ``y·(1 + d(s))`` (a source or detector gain that drifts during the scan:
    tube output, lamp or flash energy); ``mode="offset"``: ``y + d(s)`` (a drifting dark level
    or background), with ``d(s) = Σ_k c_k φ_k(s)`` over the slice index ``s`` along ``axis``
    (:func:`drift_basis`: Legendre polynomials or cos/sin pairs; no constant term — the global
    level belongs to the gain, the offset or the field).

    Args:
        y: the signal, slices along ``axis``.
        coeffs: the coefficients ``c_1 … c_K`` (numbers or 0-d tensors of ``p``): relative for
            ``"gain"``, data units for ``"offset"``.
        axis: the slice axis (projections, frames).
        basis: ``"poly"`` or ``"fourier"``.
        mode: ``"gain"`` or ``"offset"``.

    Example::

        per_slice_drift(y, [p["d1"], p["d2"]], axis=0, basis="poly")     # 2 coefficients
    """
    if mode not in ("gain", "offset"):
        raise ValueError(f"mode must be 'gain' or 'offset', got {mode!r}")
    c = _coefficients(coeffs, y)
    ax = int(axis) % y.ndim
    n = y.shape[ax]
    phi = drift_basis(n, c.numel(), basis, device=y.device, dtype=_real_dtype(y))
    d = c @ phi if c.numel() else torch.zeros(n, device=y.device, dtype=_real_dtype(y))
    view = [1] * y.ndim
    view[ax] = n
    d = d.view(view)
    return y * (1.0 + d) if mode == "gain" else y + d


# =============================================================================================
# convolutions
# =============================================================================================
def gaussian_kernel(sigma: Any, radius: int, like: torch.Tensor) -> torch.Tensor:
    """Normalized 1-D Gaussian of width ``sigma`` (pixels) on ``−radius … radius``."""
    s = _value(sigma, like).reshape(()).clamp_min(1e-3)
    t = torch.arange(-radius, radius + 1, device=like.device, dtype=_real_dtype(like))
    k = torch.exp(-0.5 * (t / s) ** 2)
    return k / k.sum()


def separable_gaussian_blur(
    x: torch.Tensor,
    sigma: Any,
    padding: str = "replicate",
    axes: int | Sequence[int] | None = None,
    truncate: float = 4.0,
) -> torch.Tensor:
    """Separable Gaussian blur of ``x`` along ``axes`` (default: every axis).

    Args:
        x: image, volume or frame stack (real or complex).
        sigma: width in pixels — a number or 0-d tensor for every axis, or one per axis.
        padding: ``"replicate"`` (default), ``"reflect"``, ``"zeros"`` (a dark surround is then
            part of the hypothesis) or ``"circular"``.
        axes: the blurred axes; pass ``axes=(-2, -1)`` for the image axes of a frame stack.
        truncate: kernel half-width in widths (taken from the current value of ``sigma``).

    The width is differentiable. Start a fitted width in the upper part of its bracket: a free
    field can imitate a blur that is too narrow but not one that is too wide.

    Example::

        separable_gaussian_blur(x, p["sigma_psf"])                   # 2-D image, all axes
        separable_gaussian_blur(frames, 1.2, axes=(-2, -1))           # each frame
    """
    if x.is_complex():
        return torch.complex(
            separable_gaussian_blur(x.real, sigma, padding, axes, truncate),
            separable_gaussian_blur(x.imag, sigma, padding, axes, truncate),
        )
    ax = _axes(x.ndim, axes)
    widths = _per_axis(sigma, len(ax), "sigma")
    out = x
    for a, s in zip(ax, widths):
        n = x.shape[a]
        if n < 2:
            continue
        s_val = float(_value(s, x).detach().abs().max())
        r = max(1, int(math.ceil(truncate * s_val)))
        if padding in ("reflect", "circular"):
            r = min(r, n - 1)
        out = _conv_axis(out, gaussian_kernel(s, r, x), a, padding)
    return out


def scatter_kernel(
    y: torch.Tensor,
    amplitude: Any,
    width: Any,
    axes: int | Sequence[int] | None = None,
    padding: str = "replicate",
) -> torch.Tensor:
    """Add a wide halo: ``y + amplitude·(G_width ∗ y)`` (scatter, veiling glare, stray light).

    Args:
        y: the primary signal (in the domain where scatter adds: intensities, not line
            integrals).
        amplitude: scatter-to-primary ratio of the halo (dimensionless, typically 0.001–0.2).
        width: width of the normalized Gaussian halo in pixels (tens of pixels; a sizeable
            fraction of the detector).
        axes: axes of the halo (default every axis; ``(-1,)`` for one detector row).
        padding: as for :func:`separable_gaussian_blur`.

    Example::

        I = beer_lambert(L, p["I0"])
        I = scatter_kernel(I, p["scatter"], p["scatter_width"], axes=(-1,))
    """
    halo = separable_gaussian_blur(y, width, padding=padding, axes=axes, truncate=3.0)
    return y + _value(amplitude, y) * halo


# =============================================================================================
# support
# =============================================================================================
def support_mask(
    x: torch.Tensor,
    radius_or_mask: Any,
    axes: int | Sequence[int] | None = None,
    soft: float = 0.0,
    center: Sequence[float] | None = None,
) -> torch.Tensor:
    """The unknown set to zero outside its support.

    Args:
        x: the field.
        radius_or_mask: a radius in pixels (number or 0-d tensor; a disc in 2-D, a ball in 3-D,
            an interval in 1-D, centred on the grid centre or ``center``), or a mask (any
            tensor with dimensions; 1 inside) that broadcasts against ``x``.
        axes: axes of the disc (default every axis; ``(-2, -1)`` for a cylinder).
        soft: edge width in pixels (``0``: a hard edge; ``> 0``: a sigmoid edge whose radius
            is differentiable).
        center: centre in pixel coordinates along ``axes`` (default ``(n − 1)/2``).

    Outside the support the data no longer constrain the field, so the prior alone sets those
    values (and the stored reconstruction keeps them): choose a radius slightly larger than the
    object.

    Example::

        mu = support_mask(x, 30.0)           # a 64 × 64 slice, zero outside r = 30 px
    """
    m_in = radius_or_mask
    if (torch.is_tensor(m_in) and m_in.ndim > 0) or (
        isinstance(m_in, Sequence) and not isinstance(m_in, str)
    ):
        m = torch.as_tensor(m_in, device=x.device)
        return x * m.to(_real_dtype(x))
    ax = _axes(x.ndim, axes)
    d2 = torch.zeros((), device=x.device, dtype=_real_dtype(x))
    for i, a in enumerate(ax):
        n = x.shape[a]
        c = (n - 1) / 2.0 if center is None else float(center[i])
        t = torch.arange(n, device=x.device, dtype=_real_dtype(x)) - c
        view = [1] * x.ndim
        view[a] = n
        d2 = d2 + t.view(view) ** 2
    d = torch.sqrt(d2)
    r = _value(m_in, x)
    if soft and soft > 0:
        m = torch.sigmoid((r - d) / float(soft))
    else:
        m = (d <= r).to(_real_dtype(x))
    return x * m


# =============================================================================================
# signal-dependent noise
# =============================================================================================
def affine_noise(level: Any, a: Any, b: Any) -> Any:
    """σ per entry of ``NOISE = {"kind": "affine", "a": a, "b": b}``: ``a + b·|level|``."""
    if torch.is_tensor(level):
        return _value(a, level) + _value(b, level) * level.abs()
    return float(a) + float(b) * abs(float(level))


def poisson_gaussian_noise(level: Any, gain: Any, read: Any) -> Any:
    """σ per entry of ``NOISE = {"kind": "poisson_gaussian", "gain": g, "read": r}``:
    ``sqrt(g·max(level, 0) + r²)``."""
    if torch.is_tensor(level):
        g, r = _value(gain, level), _value(read, level)
        return torch.sqrt(g * level.clamp_min(0.0) + r**2)
    return math.sqrt(float(gain) * max(float(level), 0.0) + float(read) ** 2)


def _levels(by_level: Any) -> list[tuple[float, float, float]]:
    rows = []
    for r in by_level or []:
        if not isinstance(r, Mapping):
            continue
        try:
            lv, sg = float(r["level"]), float(r["sigma"])
            n = float(r.get("n", 1.0) or 1.0)
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(lv) and math.isfinite(sg) and sg >= 0 and n > 0:
            rows.append((lv, sg, n))
    return rows


def _weighted_line(xs: list[float], ys: list[float], ws: list[float]) -> tuple[float, float]:
    """Weighted least-squares line ``y ≈ c0 + c1·x``."""
    sw = sum(ws)
    mx = sum(w * x for w, x in zip(ws, xs)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
    sxy = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys))
    c1 = sxy / sxx if sxx > 0 else 0.0
    return my - c1 * mx, c1


def affine_noise_from_levels(by_level: Any) -> dict[str, Any] | None:
    """``{"kind": "affine", "a", "b"}`` read off ``noise.by_level`` of ``inspect_data`` by
    weighted least squares of σ against the level (``b ≥ 0``, ``a ≥ 0``); ``None`` with fewer
    than two levels.

    Example::

        affine_noise_from_levels([{"level": 10, "sigma": 0.7, "n": 64},
                                  {"level": 90, "sigma": 2.3, "n": 64}])   # a 0.5, b 0.02
    """
    rows = _levels(by_level)
    if len(rows) < 2:
        return None
    xs, ys, ws = [abs(r[0]) for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    a, b = _weighted_line(xs, ys, ws)
    if b < 0:
        b, a = 0.0, sum(w * y for w, y in zip(ws, ys)) / sum(ws)
    if a < 0:  # through the origin
        a = 0.0
        sxx = sum(w * x * x for w, x in zip(ws, xs))
        b = max(0.0, sum(w * x * y for w, x, y in zip(ws, xs, ys)) / sxx) if sxx > 0 else 0.0
    if a <= 0 and b <= 0:
        return None
    return {"kind": "affine", "a": float(f"{a:.4g}"), "b": float(f"{b:.4g}")}


def poisson_gaussian_from_levels(by_level: Any) -> dict[str, Any] | None:
    """``{"kind": "poisson_gaussian", "gain", "read"}`` read off ``noise.by_level``: weighted
    least squares of σ² against the level, ``σ² = gain·level + read²`` (both ``≥ 0``); ``None``
    with fewer than two levels.

    Example::

        poisson_gaussian_from_levels(inspect["noise"]["by_level"])
    """
    rows = [r for r in _levels(by_level) if r[0] >= 0]
    if len(rows) < 2:
        return None
    xs, ys, ws = [r[0] for r in rows], [r[1] ** 2 for r in rows], [r[2] for r in rows]
    r2, g = _weighted_line(xs, ys, ws)
    if g < 0:
        g, r2 = 0.0, sum(w * y for w, y in zip(ws, ys)) / sum(ws)
    if r2 < 0:
        r2 = 0.0
        sxx = sum(w * x * x for w, x in zip(ws, xs))
        g = max(0.0, sum(w * x * y for w, x, y in zip(ws, xs, ys)) / sxx) if sxx > 0 else 0.0
    if g <= 0 and r2 <= 0:
        return None
    return {
        "kind": "poisson_gaussian",
        "gain": float(f"{g:.4g}"),
        "read": float(f"{math.sqrt(r2):.4g}"),
    }


# =============================================================================================
# statistics of the measurement
# =============================================================================================
def data_stat(
    stat: str,
    per: int,
    *,
    axis: int | None = None,
    edges: int | None = None,
    index: Sequence[int] | None = None,
    like: torch.Tensor | None = None,
) -> torch.Tensor:
    """A statistic of the measurement of the current recording, one value per slice.

    A quantity that changes from slice to slice without a law (the source output of every
    projection, the dark level of every frame) can be read off the data where the data see it
    directly, instead of being parametrized: a parametrization fitted to one recording need not
    hold on another, a statistic follows the recording.

    Args:
        stat: ``"mean"``, ``"median"``, ``"min"`` or ``"max"``.
        per: the slice axis; the result has one value per index along it.
        axis: an axis (not ``per``) along which the region is restricted, with
        edges: the first and last ``edges`` indices along ``axis`` (e.g. the outer detector bins,
            which see no object), or
        index: ``(lo, hi)``: indices ``lo … hi − 1`` along ``axis`` (negative values count from
            the end). Without ``axis`` the whole slice is used.
        like: a tensor whose device and dtype the result takes (default: those of the
            experiment).

    The reduction runs over every other axis and over observed entries only, held-out ones
    included (the statistic of a held-out slice comes from that slice's own region). The values
    are constants (no gradient), cached per recording; call it at module level or inside
    ``forward``. During a transfer the recording is the second one, so the values follow it.
    The evidence lists the statistics a model used and the share of the held-out entries inside
    their regions; each distinct statistic counts as one parameter in the score, and a model may
    use at most four. It raises outside an experiment and when a slice has no observed entry in
    the region (the dry run of a proposal reports both).

    Example::

        I0 = data_stat("mean", per=0, axis=1, edges=4)        # open beam of every projection

        def forward(x, p):
            return beer_lambert(FANBEAM({"mu": x}), I0.to(x)[:, None])
    """
    return _data_context.statistic(stat, per, axis=axis, edges=edges, index=index, like=like)


#: the blocks a model file may import (the cheat sheet lists them)
BLOCKS: tuple[str, ...] = (
    "affine_response",
    "bounded_polynomial",
    "per_slice_drift",
    "drift_basis",
    "separable_gaussian_blur",
    "gaussian_kernel",
    "scatter_kernel",
    "support_mask",
    "saturation",
    "beer_lambert",
    "affine_noise",
    "poisson_gaussian_noise",
    "affine_noise_from_levels",
    "poisson_gaussian_from_levels",
    "data_stat",
)

__all__ = ["BLOCKS", "DRIFT_BASES", "PADDINGS", *BLOCKS]
