"""Residual screening: rank candidate mechanisms on a finished experiment, without an inversion.

:func:`screen` reads the stored data, prediction, masks and noise level of an experiment
(``recon.npz``) and fits each candidate correction family to the residual ``r = y − prediction``
by weighted linear least squares (weights ``1/σ²``, the experiment's noise model) on the fitted
entries, with the field held fixed. For every candidate it reports

* the fraction of the residual energy (``Σ r²/σ²``) the correction removes on the fitted entries
  and on the held-out entries — the latter, with coefficients fitted without them, is the honest
  number;
* the chance level ``k / n_fit`` (what ``k`` coefficients remove from white noise), the χ the
  corrected prediction would reach, and the share of the removable misfit (``1 − 1/χ²``) the
  correction explains;
* the fitted coefficients in natural units (gains, offsets in data units, widths and shifts in
  pixels), in the conventions of :mod:`nefi.scientist.mechanisms`, so they can serve as initial
  values and brackets of the next model.

Candidates (the families that apply to the data's shape are screened; ``candidates`` selects by
name or prefix)::

    gain_offset        prediction·g + o
    poly2, poly3       response polynomial of the prediction (bounded_polynomial + affine_response)
    slices_axis{a}     a gain and an offset per slice along axis a (per view / frame / row / bin)
    border_axis{a}     every slice along a rescaled by data / prediction over its border along
                       the last other axis (first and last 5 %, at least 2 entries; held-out
                       slices by their own border): a per-slice level read off with data_stat
    drift_poly         gain and offset drifting along the slice axis, Legendre degree 3
    drift_fourier      the same with cos/sin terms of order 2 (the angle of a full turn)
    blur, blur_last    separable Gaussian blur over the image axes / along the last axis (a
                       negative weight is sharpening, an unsharp mask: the data are sharper)
    scatter            a wide Gaussian halo added to the prediction
    offset_surface     additive degree-2 surface over the image axes
    gain_surface       multiplicative degree-2 surface (flat field, illumination)
    shift, shift_drift sub-pixel shift (first order), constant or drifting with the slice index
    lag                a fraction of the previous slices carried into each slice (afterglow)
    support_hull       the prediction outside the object's convex hull rescaled
    support_radius     the same outside a band around the centre of the last axis (a disc for
                       projections)
    support_rows       the same outside the object's extent along each line of the last axis
    beer_lambert       an exponential or logarithmic map between prediction and data

Every candidate includes a global offset. The ranking is by the held-out removal minus its noise
(:func:`holdout_noise`, one standard error, which grows with the number of coefficients) and
0.01 % per coefficient — by the fitted removal minus the chance level when nothing is held out —
so a flexible family must beat a simple one by more than it can by chance. A screen is evidence,
not a model: see :data:`CAUTION`.

Example::

    from nefi.scientist.screening import screen, screen_markdown
    result = screen("runs/x/experiments/v1/recon.npz")
    print(screen_markdown(result))
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

#: per-coefficient penalty of the ranking (fraction of the residual energy)
PARSIMONY = 1e-4
#: axes shorter than this are not image axes (blur, surfaces, shifts)
MIN_AXIS = 4
#: per-slice families are screened along axes of at most this many slices
MAX_SLICES = 4096
#: Gaussian widths (pixels) of the blur candidates
BLUR_WIDTHS: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
#: halo widths of the scatter candidate, as fractions of the image size
SCATTER_FRACTIONS: tuple[float, ...] = (1 / 16, 1 / 8, 1 / 4)
#: decay lengths (slices) of the lag candidate
LAG_TAUS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
#: border of the border-level candidate: this fraction of the other axis at each end, and at
#: least BORDER_MIN entries
BORDER_FRACTION = 0.05
BORDER_MIN = 2
DRIFT_POLY_DEGREE = 3
DRIFT_FOURIER_TERMS = 4  # cos/sin of orders 1 and 2
#: slices listed one by one in a per-slice summary
MAX_LISTED = 24

CAUTION = (
    "A screen fits each correction to the stored residual with the field held fixed. It ranks "
    "candidate mechanisms; it is evidence, not a model: keep a mechanism only when an experiment "
    "with it predicts the held-out data better. During an inversion the field can absorb part of "
    "a mechanism (or a mechanism part of the field), so the fractions are indicative and not "
    "additive, and a correction that removes much of the fitted misfit but little of the "
    "held-out misfit is over-fitting. Every candidate includes a global offset; compare with "
    "gain_offset to see what a mechanism adds beyond a global gain and offset."
)

#: candidate families and what they test (``slices_axis{a}`` stands for every axis ``a``)
CANDIDATES: dict[str, str] = {
    "gain_offset": "global gain and offset: g·prediction + o",
    "poly2": "response polynomial of degree 2 in the prediction",
    "poly3": "response polynomial of degree 3 in the prediction",
    "slices_axis": "a gain and an offset per slice along one axis",
    "border_axis": "every slice along one axis rescaled by data / prediction over its border "
    "along the last other axis (models with data_stat('mean', per=a, axis=b, edges=k))",
    "drift_poly": "gain and offset drifting along the slice axis (Legendre, degree 3)",
    "drift_fourier": "gain and offset drifting along the slice axis (cos/sin, orders 1-2)",
    "blur": "separable Gaussian blur of the prediction over the image axes",
    "blur_last": "Gaussian blur along the last axis only (detector or spectral resolution)",
    "scatter": "a wide Gaussian halo added to the prediction (scatter, glare, stray light)",
    "offset_surface": "additive degree-2 surface over the image axes (background)",
    "gain_surface": "multiplicative degree-2 surface over the image axes (flat field)",
    "shift": "sub-pixel shift of the prediction along each image axis (first order)",
    "shift_drift": "a shift along the image axes that drifts with the slice index",
    "lag": "a fraction of the previous slices carried into each slice (afterglow, lag)",
    "support_hull": "the prediction outside the object's convex hull rescaled (support)",
    "support_rows": "the prediction outside the object's extent along each line rescaled",
    "support_radius": "the prediction outside a band around the centre of the last axis "
    "rescaled (for projections: outside a disc around the rotation centre)",
    "beer_lambert": "exponential or logarithmic map between prediction and data",
}


class ScreeningError(ValueError):
    """The screen cannot run (no prediction, unknown candidate, nothing to fit)."""


# =============================================================================================
# helpers
# =============================================================================================
def _sig(v: Any, digits: int = 4) -> Any:
    """Round floats (recursively) to ``digits`` significant digits; non-finite → ``None``."""
    if isinstance(v, Mapping):
        return {k: _sig(x, digits) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_sig(x, digits) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return 0.0 if v == 0 else float(f"{v:.{digits}g}")
    return v


def _summary(values: np.ndarray, listed: bool = True) -> dict[str, Any]:
    """mean / std / min / max (with the slice of each extreme) of per-slice values."""
    v = np.asarray(values, float)
    out: dict[str, Any] = {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "min": float(v.min()),
        "max": float(v.max()),
        "argmin": int(v.argmin()),
        "argmax": int(v.argmax()),
    }
    if listed and v.size <= MAX_LISTED:
        out["values"] = [float(x) for x in v]
    return out


def _view(n: int, axis: int, ndim: int) -> list[int]:
    shape = [1] * ndim
    shape[axis] = n
    return shape


def _gauss(sigma: float, truncate: float = 4.0) -> np.ndarray:
    r = max(1, int(math.ceil(truncate * sigma)))
    t = np.arange(-r, r + 1, dtype=float)
    k = np.exp(-0.5 * (t / max(sigma, 1e-3)) ** 2)
    return k / k.sum()


def _convolve_axis(a: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    """Same-size convolution along ``axis`` with edge (replicate) padding, by FFT."""
    r = (k.size - 1) // 2
    am = np.moveaxis(a, axis, -1)
    n = am.shape[-1]
    ap = np.pad(am, [(0, 0)] * (am.ndim - 1) + [(r, r)], mode="edge")
    m = ap.shape[-1] + k.size - 1
    out = np.fft.irfft(np.fft.rfft(ap, m, axis=-1) * np.fft.rfft(k, m), m, axis=-1)
    return np.moveaxis(out[..., 2 * r : 2 * r + n], -1, axis)


def _smooth(a: np.ndarray, sigma: float, axes: Sequence[int], truncate: float = 4.0) -> np.ndarray:
    out = a
    k = _gauss(sigma, truncate)
    for ax in axes:
        out = _convolve_axis(out, k, ax)
    return out


def _drift_rows(n: int, k: int, basis: str) -> np.ndarray:
    """The drift basis of :func:`nefi.scientist.mechanisms.drift_basis` (``(k, n)``)."""
    from .mechanisms import drift_basis

    return drift_basis(n, k, basis).numpy()


# =============================================================================================
# data
# =============================================================================================
@dataclass
class _Data:
    y: np.ndarray
    p: np.ndarray  # prediction (non-finite entries replaced; only used where valid)
    r: np.ndarray  # residual, 0 where invalid
    w: np.ndarray  # 1/σ², 0 where invalid
    fit: np.ndarray
    hold: np.ndarray
    image_axes: list[int]
    slice_axis: int | None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.y.shape

    @property
    def ndim(self) -> int:
        return self.y.ndim


@dataclass
class _Correction:
    """One fitted candidate: the predicted residual ``corr`` and its coefficients."""

    name: str
    k: int
    corr: np.ndarray
    coefficients: dict[str, Any]
    summary: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    description: str = ""  # replaces the family's line of CANDIDATES


def _lsq(d: _Data, cols: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares ``r ≈ Σ c_j col_j`` on the fitted entries: ``(c, Σ c_j col_j)``."""
    sw = np.sqrt(d.w[d.fit])
    full = [np.broadcast_to(c, d.shape) for c in cols]
    a = np.stack([c[d.fit] for c in full], axis=1) * sw[:, None]
    b = d.r[d.fit] * sw
    norms = np.linalg.norm(a, axis=0)
    norms[~(norms > 0)] = 1.0
    coef, *_ = np.linalg.lstsq(a / norms, b, rcond=None)
    coef = coef / norms
    corr = np.zeros(d.shape)
    for c, col in zip(coef, full):
        corr = corr + c * col
    return coef, corr


def _removed(d: _Data, corr: np.ndarray, mask: np.ndarray) -> float | None:
    if not mask.any():
        return None
    e0 = float(np.sum(d.w[mask] * d.r[mask] ** 2))
    if e0 <= 0:
        return 0.0
    e1 = float(np.sum(d.w[mask] * (d.r[mask] - corr[mask]) ** 2))
    return 1.0 - e1 / e0


def _best_on_fit(d: _Data, trials: list[tuple[Any, list[np.ndarray]]]):
    """Fit every ``(key, columns)`` trial; the best on the fitted entries and the grid."""
    best = None
    grid = []
    for key, cols in trials:
        coef, corr = _lsq(d, cols)
        rem = _removed(d, corr, d.fit) or 0.0
        grid.append((key, rem))
        if best is None or rem > best[3]:
            best = (key, coef, corr, rem)
    return best, grid


# =============================================================================================
# candidate families
# =============================================================================================
def _gain_offset(d: _Data) -> _Correction:
    coef, corr = _lsq(d, [d.p, np.ones(1)])
    g, o = 1.0 + coef[0], coef[1]
    return _Correction(
        "gain_offset",
        2,
        corr,
        {"gain": g, "offset": o},
        f"gain {g:.4g}, offset {o:.4g}",
    )


def _poly(d: _Data, order: int) -> _Correction:
    pf = d.p[d.fit]
    s = float(np.max(np.abs(pf))) if pf.size else 1.0
    s = s if s > 0 else 1.0
    t = d.p / s
    # residual ≈ c_0 + c_1 t + c_2 t² + …  ⇒  prediction' = gain·(p + s Σ_k q_k t^k) + offset
    coef, corr = _lsq(d, [np.ones(1)] + [t**j for j in range(1, order + 1)])
    gain = 1.0 + coef[1] / s
    offset = float(coef[0])
    poly = [float(c / (s * gain)) if gain != 0 else math.nan for c in coef[2:]]
    shown = ", ".join(f"{c:.3g}" for c in poly)
    return _Correction(
        f"poly{order}",
        order + 1,
        corr,
        {"gain": gain, "offset": offset, "scale": s, "poly": poly},
        f"gain {gain:.4g}, offset {offset:.4g}, c_2..c_{order} = [{shown}] at scale {s:.4g}",
        {
            "model": "affine_response(bounded_polynomial(y, poly, order, scale), gain, offset)",
            "order": order,
        },
    )


def _slices(d: _Data, axis: int) -> _Correction:
    n = d.shape[axis]
    other = tuple(i for i in range(d.ndim) if i != axis)
    wf = d.w * d.fit
    p, r = d.p, d.r
    s0 = wf.sum(other)
    sp = (wf * p).sum(other)
    spp = (wf * p * p).sum(other)
    sr = (wf * r).sum(other)
    spr = (wf * p * r).sum(other)
    det = s0 * spp - sp**2
    have = s0 > 0
    # a gain needs signal: slices whose prediction barely varies get an offset only
    pf, wv = p[d.fit], d.w[d.fit]
    mean = float(np.sum(wv * pf) / np.sum(wv))
    var_all = float(np.sum(wv * (pf - mean) ** 2) / np.sum(wv))
    var_s = np.zeros(n)
    var_s[have] = det[have] / s0[have] ** 2
    full = have & (var_s > 1e-4 * var_all) & (det > 0)
    a = np.zeros(n)
    b = np.zeros(n)
    a[full] = (s0 * spr - sp * sr)[full] / det[full]
    b[full] = (spp * sr - sp * spr)[full] / det[full]
    only = have & ~full
    b[only] = sr[only] / s0[only]
    missing = ~have
    idx = np.arange(n)
    if missing.any() and have.any():  # held-out slices: interpolate from the fitted ones
        a[missing] = np.interp(idx[missing], idx[have], a[have])
        b[missing] = np.interp(idx[missing], idx[have], b[have])
    view = _view(n, axis, d.ndim)
    corr = a.reshape(view) * p + b.reshape(view)
    gains, offsets = 1.0 + a[full], b[have]
    coeffs: dict[str, Any] = {
        "axis": axis,
        "n_slices": n,
        "gain": _summary(gains) if gains.size else None,
        "offset": _summary(offsets) if offsets.size else None,
    }
    if missing.any():
        held = [int(i) for i in idx[missing]]
        coeffs["interpolated"] = held if len(held) <= MAX_LISTED else len(held)
    if only.any():
        coeffs["offset_only"] = int(only.sum())  # slices without signal for a gain
    parts = []
    if gains.size:
        parts.append(f"gain {gains.min():.4g}…{gains.max():.4g} (std {gains.std():.2g})")
    if offsets.size:
        parts.append(f"offset {offsets.min():.4g}…{offsets.max():.4g} (std {offsets.std():.2g})")
    text = ", ".join(parts) or "no fitted slices"
    k = 2 * int(full.sum()) + int(only.sum())
    return _Correction(f"slices_axis{axis}", k, corr, coeffs, text)


def _border(d: _Data, axis: int, other: int) -> _Correction | None:
    """Every slice along ``axis`` rescaled by data / prediction, both averaged over the border
    of the slice: the first and last :data:`BORDER_FRACTION` of ``other`` (at least
    :data:`BORDER_MIN` entries each side), observed entries only, held-out ones included — the
    rule of ``data_stat``, so a held-out slice is rescaled by its own border. Plus a global
    offset fitted on the fitted entries."""
    n_o = d.shape[other]
    k = max(BORDER_MIN, int(math.ceil(BORDER_FRACTION * n_o)))
    if 2 * k >= n_o:
        return None
    line = np.zeros(n_o, bool)
    line[:k] = True
    line[n_o - k :] = True
    use = np.broadcast_to(line.reshape(_view(n_o, other, d.ndim)), d.shape) & (d.fit | d.hold)
    rest = tuple(i for i in range(d.ndim) if i != axis)
    cnt = use.sum(rest)
    sy = np.where(use, d.y, 0.0).sum(rest)
    sp = np.where(use, d.p, 0.0).sum(rest)
    scale = float(np.max(np.abs(d.p[d.fit]))) if d.fit.any() else 0.0
    ok = (cnt > 0) & (np.abs(sp) > 1e-9 * max(scale, 1e-300) * np.maximum(cnt, 1))
    if not ok.any():
        return None
    ratio = np.ones(d.shape[axis])
    ratio[ok] = sy[ok] / sp[ok]
    corr = d.p * (ratio.reshape(_view(ratio.size, axis, d.ndim)) - 1.0)
    wf = d.w * d.fit
    offset = float(np.sum(wf * (d.r - corr)) / np.sum(wf)) if wf.sum() > 0 else 0.0
    corr = corr + offset
    call = f"data_stat('mean', per={axis}, axis={other}, edges={k})"
    coeffs: dict[str, Any] = {
        "axis": axis,
        "border_axis": other,
        "edges": k,
        "ratio": _summary(ratio[ok]),
        "offset": offset,
        "call": call,
    }
    if (~ok).any():
        coeffs["no_border_signal"] = int((~ok).sum())
    text = (
        f"per-slice scale data / prediction over the border ({k} entries at each end of axis "
        f"{other}): {ratio[ok].min():.4g}…{ratio[ok].max():.4g} (std {ratio[ok].std():.2g})"
    )
    return _Correction(
        f"border_axis{axis}",
        2,
        corr,
        coeffs,
        text,
        {
            "model": f"a per-slice level read off the data, {call}, in place of a fitted "
            "or parametrized one (e.g. the open beam of every projection)"
        },
        description=(
            f"every slice along axis {axis} rescaled by the ratio of the data's mean to the "
            f"prediction's mean over its first and last {k} entries along axis {other}; models "
            f"with {call}"
        ),
    )


def _drift(d: _Data, basis: str) -> _Correction:
    ax = d.slice_axis
    assert ax is not None
    n = d.shape[ax]
    k = DRIFT_POLY_DEGREE if basis == "poly" else DRIFT_FOURIER_TERMS
    k = min(k, max(1, n - 2))
    phi = _drift_rows(n, k, basis)
    view = _view(n, ax, d.ndim)
    rows = [np.ones(n)] + [phi[j] for j in range(phi.shape[0])]
    cols = [d.p * f.reshape(view) for f in rows] + [f.reshape(view) for f in rows]
    coef, corr = _lsq(d, cols)
    m = len(rows)
    a, b = coef[:m], coef[m:]
    gain0 = 1.0 + a[0]
    gain_curve = gain0 + a[1:] @ phi
    offset_curve = b[0] + b[1:] @ phi
    gd = [float(c / gain0) if gain0 != 0 else math.nan for c in a[1:]]
    coeffs = {
        "axis": ax,
        "basis": basis,
        "gain": gain0,
        "offset": b[0],
        "gain_drift": gd,
        "offset_drift": [float(c) for c in b[1:]],
        "gain_range": [float(gain_curve.min()), float(gain_curve.max())],
        "offset_range": [float(offset_curve.min()), float(offset_curve.max())],
    }
    rel = (gain_curve.max() - gain_curve.min()) / abs(gain0) if gain0 else math.nan
    text = (
        f"gain {gain_curve.min():.4g}…{gain_curve.max():.4g} ({100 * rel:.2g} % peak to peak), "
        f"offset {offset_curve.min():.4g}…{offset_curve.max():.4g} along axis {ax}"
    )
    return _Correction(
        f"drift_{basis}",
        2 * m,
        corr,
        coeffs,
        text,
        {
            "model": f"per_slice_drift(y, gain_drift, axis={ax}, basis={basis!r}) and "
            f"per_slice_drift(y, offset_drift, axis={ax}, basis={basis!r}, mode='offset')"
        },
    )


def _blur(d: _Data, axes: list[int], name: str) -> _Correction | None:
    n_min = min(d.shape[a] for a in axes)
    widths = [s for s in BLUR_WIDTHS if 3.0 * s < n_min]
    if not widths:
        return None
    one = np.ones(1)
    trials = [(s, [_smooth(d.p, s, axes) - d.p, one]) for s in widths]
    best, grid = _best_on_fit(d, trials)
    s, coef, corr, _ = best
    alpha = float(coef[0])
    # α(G_σ ∗ p − p) ≈ (α σ² / 2) ∇²p: the variance α σ² of an added Gaussian when α > 0, an
    # unsharp mask (the data sharper than the prediction) when α < 0
    eq = math.copysign(s * math.sqrt(abs(alpha)), alpha) if alpha else 0.0
    if alpha < 0:
        summary = (
            f"sharpening (negative blur) by ≈ {-eq:.3g} px: σ {s:g} px × {alpha:.3g} over axes "
            f"{list(axes)}, an unsharp mask — the data are sharper than the prediction"
        )
    else:
        summary = f"σ {s:g} px × {alpha:.3g} (an added PSF of ≈ {eq:.3g} px) over axes {list(axes)}"
    return _Correction(
        name,
        2,
        corr,
        {
            "sigma_px": s,
            "alpha": alpha,
            "sigma_equivalent_px": eq,
            "sharpening": alpha < 0,
            "offset": coef[1],
            "axes": list(axes),
        },  # fmt: skip
        summary,
        {"grid": [{"sigma_px": k, "removed_fit": v} for k, v in grid]},
    )


def _scatter(d: _Data) -> _Correction | None:
    axes = d.image_axes
    size = math.exp(np.mean([math.log(d.shape[a]) for a in axes]))
    widths = sorted({max(2.0, round(f * size, 1)) for f in SCATTER_FRACTIONS})
    one = np.ones(1)
    trials = [(w, [_smooth(d.p, w, axes, truncate=3.0), one]) for w in widths]
    best, grid = _best_on_fit(d, trials)
    w, coef, corr, _ = best
    return _Correction(
        "scatter",
        2,
        corr,
        {"width_px": w, "amplitude": coef[0], "offset": coef[1], "axes": list(axes)},
        f"halo of width {w:g} px, amplitude {coef[0]:.3g} of the prediction",
        {
            "grid": [{"width_px": k, "removed_fit": v} for k, v in grid],
            "model": f"scatter_kernel(y, amplitude, width, axes={tuple(axes)})",
        },
    )


def _surface_terms(d: _Data) -> tuple[list[str], list[np.ndarray]]:
    axes = d.image_axes
    coords = []
    for a in axes:
        n = d.shape[a]
        u = np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)
        coords.append(u.reshape(_view(n, a, d.ndim)))
    if len(coords) == 1:
        (u,) = coords
        return ["1", "u", "u2"], [np.ones(1), u, u**2]
    u, v = coords
    return ["1", "u", "v", "u2", "uv", "v2"], [np.ones(1), u, v, u**2, u * v, v**2]


def _surface(d: _Data, gain: bool) -> _Correction:
    names, terms = _surface_terms(d)
    cols = [d.p * t for t in terms] + [np.ones(1)] if gain else list(terms)
    coef, corr = _lsq(d, cols)
    m = len(terms)
    surf = np.zeros(1)
    for c, t in zip(coef[:m], terms):
        surf = surf + c * t
    surf = np.broadcast_to(surf, d.shape)
    coeffs: dict[str, Any] = {
        "axes": list(d.image_axes),
        "terms": {k: float(c) for k, c in zip(names, coef[:m])},
        "coordinates": "u, v from -1 to 1 along the image axes",
    }
    if gain:
        coeffs.update(gain_range=[1.0 + float(surf.min()), 1.0 + float(surf.max())])
        coeffs["offset"] = float(coef[m])
        text = f"gain map {1 + surf.min():.4g}…{1 + surf.max():.4g}"
        return _Correction("gain_surface", m + 1, corr, coeffs, text)
    coeffs.update(range=[float(surf.min()), float(surf.max())])
    return _Correction(
        "offset_surface", m, corr, coeffs, f"offset map {surf.min():.4g}…{surf.max():.4g}"
    )


def _shift(d: _Data) -> _Correction:
    grads = [np.gradient(d.p, axis=a) for a in d.image_axes]
    coef, corr = _lsq(d, grads + [np.ones(1)])
    shifts = {str(a): float(-c) for a, c in zip(d.image_axes, coef)}
    text = ", ".join(f"{v:+.3g} px along axis {a}" for a, v in shifts.items())
    return _Correction(
        "shift",
        len(grads) + 1,
        corr,
        {
            "shift_px": shifts,
            "offset": float(coef[-1]),
            "sign": "positive: the prediction should move towards higher indices",
        },  # fmt: skip
        text,
    )


def _shift_drift(d: _Data) -> _Correction | None:
    ax = d.slice_axis
    assert ax is not None
    targets = [a for a in d.image_axes if a != ax]
    if d.ndim == 2:
        targets = targets[-1:]
    if not targets:
        return None
    n = d.shape[ax]
    view = _view(n, ax, d.ndim)
    rows = [np.ones(n)] + list(_drift_rows(n, 2, "poly")) + list(_drift_rows(n, 2, "fourier"))
    labels = ["1", "P1", "P2", "cos", "sin"]
    cols = []
    for a in targets:
        g = np.gradient(d.p, axis=a)
        cols += [g * f.reshape(view) for f in rows]
    coef, corr = _lsq(d, cols + [np.ones(1)])
    m = len(rows)
    out: dict[str, Any] = {"axis": ax, "basis": labels}
    parts = []
    for i, a in enumerate(targets):
        c = -coef[i * m : (i + 1) * m]
        curve = np.stack(rows).T @ c
        out[f"shift_axis{a}"] = {
            "coefficients": [float(x) for x in c],
            "range_px": [float(curve.min()), float(curve.max())],
            "mean_px": float(curve.mean()),
            "fourier_amplitude_px": float(math.hypot(c[3], c[4])),
        }
        parts.append(f"axis {a}: {curve.min():+.3g}…{curve.max():+.3g} px")
    out["offset"] = float(coef[-1])
    return _Correction(
        "shift_drift",
        m * len(targets) + 1,
        corr,
        out,
        "shift drifting with the slice index, " + "; ".join(parts),
    )


def _lag(d: _Data) -> _Correction | None:
    ax = d.slice_axis
    assert ax is not None
    n = d.shape[ax]
    trials = []
    for tau in LAG_TAUS:
        kmax = min(n - 1, int(math.ceil(4 * tau)))
        if kmax < 1:
            continue
        wts = np.exp(-np.arange(1, kmax + 1) / tau)
        wts = wts / wts.sum()
        pm = np.moveaxis(d.p, ax, 0)
        q = np.zeros_like(pm)
        for k, wk in enumerate(wts, start=1):
            prev = np.concatenate([np.repeat(pm[:1], k, axis=0), pm[:-k]], axis=0)
            q += wk * (prev - pm)
        trials.append((tau, [np.moveaxis(q, 0, ax), np.ones(1)]))
    if not trials:
        return None
    best, grid = _best_on_fit(d, trials)
    tau, coef, corr, _ = best
    return _Correction(
        "lag",
        2,
        corr,
        {"axis": ax, "tau_slices": tau, "fraction": float(coef[0]), "offset": float(coef[1])},
        f"{coef[0]:.3g} of the previous slices (decay {tau:g} slices) along axis {ax}",
        {"grid": [{"tau_slices": k, "removed_fit": v} for k, v in grid]},
    )


def _object(d: _Data) -> np.ndarray | None:
    """Entries where the prediction departs from its background level (the border median)."""
    valid = d.w > 0
    border = np.zeros(d.shape, bool)
    for a in d.image_axes:
        n = d.shape[a]
        m = max(1, n // 10)
        idx = [slice(None)] * d.ndim
        idx[a] = slice(0, m)
        border[tuple(idx)] = True
        idx[a] = slice(n - m, n)
        border[tuple(idx)] = True
    sel = border & valid
    if not sel.any():
        return None
    dev = np.abs(d.p - float(np.median(d.p[sel])))
    top = float(np.percentile(dev[valid], 99.5)) if valid.any() else 0.0
    if not top > 0:
        return None
    return dev > 0.1 * top


def _hull_mask(obj2: np.ndarray) -> np.ndarray | None:
    pts = np.argwhere(obj2).astype(float)
    if len(pts) < 3:
        return None
    grid = np.argwhere(np.ones(obj2.shape, bool)).astype(float)
    try:
        from scipy.spatial import ConvexHull

        eq = ConvexHull(pts).equations  # unit normals: n·x + c <= 0 inside
        inside = np.all(grid @ eq[:, :2].T + eq[:, 2] <= 1.0 + 1e-9, axis=1)
    except Exception:  # noqa: BLE001 - degenerate (collinear) sets: the bounding box
        lo, hi = pts.min(0) - 1, pts.max(0) + 1
        inside = np.all((grid >= lo) & (grid <= hi), axis=1)
    return inside.reshape(obj2.shape)


def _support(d: _Data, kind: str) -> _Correction | None:
    obj = _object(d)
    if obj is None:
        return None
    extra: dict[str, Any] = {}
    if kind == "radius":  # a band around the centre of the last axis, the same everywhere
        last = d.ndim - 1
        n = d.shape[last]
        hit = np.flatnonzero(np.moveaxis(obj, last, -1).reshape(-1, n).any(0))
        if hit.size == 0:
            return None
        c = (n - 1) / 2.0
        radius = float(max(abs(hit.min() - c), abs(hit.max() - c)) + 1.0)
        band = np.abs(np.arange(n) - c) <= radius
        inside = np.broadcast_to(band.reshape(_view(n, last, d.ndim)), d.shape)
        name = "support_radius"
        extra["radius_px"] = radius
    elif kind == "rows" or len(d.image_axes) < 2:
        last = d.ndim - 1
        om = np.moveaxis(obj, last, -1)
        n = om.shape[-1]
        has = om.any(-1)
        first = om.argmax(-1)
        lastx = n - 1 - om[..., ::-1].argmax(-1)
        idx = np.arange(n)
        inside = has[..., None] & (idx >= first[..., None] - 1) & (idx <= lastx[..., None] + 1)
        inside = np.moveaxis(inside, -1, last)
        name = "support_rows"
    else:
        a0, a1 = d.image_axes[-2:]
        others = tuple(i for i in range(d.ndim) if i not in (a0, a1))
        obj2 = obj.any(axis=others) if others else obj
        hull = _hull_mask(obj2)
        if hull is None:
            return None
        inside = np.broadcast_to(hull.reshape(_view_pair(d, a0, a1)), d.shape)
        name = "support_hull"
    out = ~inside
    valid = d.w > 0
    frac = float(out[valid].mean()) if valid.any() else 0.0
    if not 0.02 <= frac <= 0.98 or not (out & d.fit).any():
        return None
    o = out.astype(float)
    coef, corr = _lsq(d, [d.p * o, o, np.ones(1)])
    return _Correction(
        name,
        3,
        corr,
        {
            **extra,
            "outside_fraction": frac,
            "scale_outside": 1.0 + float(coef[0]),
            "offset_outside": float(coef[1]),
            "offset": float(coef[2]),
        },
        f"outside the support ({100 * frac:.0f} % of the entries) the data ≈ "
        f"{1 + coef[0]:.3g}·prediction {coef[1] + coef[2]:+.3g}",
        {"model": "support_mask(x, radius_or_mask) on the field"},
    )


def _view_pair(d: _Data, a0: int, a1: int) -> list[int]:
    shape = [1] * d.ndim
    shape[a0], shape[a1] = d.shape[a0], d.shape[a1]
    return shape


def _exp_map(d: _Data) -> tuple[Any, ...] | None:
    """``data ≈ dark + exp(a + b·prediction)``: the best dark level on the fitted entries."""
    yf = d.y[d.fit]
    if yf.size < 8:
        return None
    lo, span = float(yf.min()), float(np.ptp(yf))
    if not span > 0:
        return None
    darks = [lo - e * span for e in (1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 2.0)]
    if lo > 0:
        darks.append(0.0)
    best = None
    for dark in darks:
        z = d.y - dark
        ok = d.fit & (z > 0)
        if ok.sum() < 8:
            continue
        lz = np.log(np.where(z > 0, z, 1.0))
        sw = np.sqrt(d.w[ok]) * z[ok]  # var(log z) ≈ σ²/z²
        a = np.stack([np.ones(int(ok.sum())), d.p[ok]], axis=1) * sw[:, None]
        coef, *_ = np.linalg.lstsq(a, lz[ok] * sw, rcond=None)
        expo = np.clip(coef[0] + coef[1] * d.p, -700.0, 700.0)
        corr = dark + np.exp(expo) - d.p
        rem = _removed(d, corr, d.fit)
        if rem is not None and (best is None or rem > best[0]):
            best = (rem, dark, float(coef[0]), float(coef[1]), corr)
    return best


def _log_map(d: _Data) -> tuple[Any, ...] | None:
    """``data ≈ a + b·log(prediction − dark)`` for a positive prediction."""
    valid = d.w > 0
    pv = d.p[valid]
    if pv.size < 8:
        return None
    lo, span = float(pv.min()), float(np.ptp(pv))
    if not span > 0:
        return None
    darks = [lo - e * span for e in (1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 2.0)]
    if lo > 0:
        darks.append(0.0)
    best = None
    sw = np.sqrt(d.w[d.fit])
    for dark in darks:
        z = d.p - dark
        if not (z[valid] > 0).all():
            continue
        lz = np.log(np.where(z > 0, z, 1.0))
        # the map replaces the prediction: data ≈ a + b·log(prediction − dark)
        a = np.stack([np.ones(int(d.fit.sum())), lz[d.fit]], axis=1) * sw[:, None]
        coef, *_ = np.linalg.lstsq(a, d.y[d.fit] * sw, rcond=None)
        corr = coef[0] + coef[1] * lz - d.p
        rem = _removed(d, corr, d.fit)
        if rem is not None and (best is None or rem > best[0]):
            best = (rem, dark, float(coef[0]), float(coef[1]), corr)
    return best


def _beer_lambert(d: _Data) -> _Correction | None:
    e, lg = _exp_map(d), _log_map(d)
    if e is None and lg is None:
        return None
    detail = {}
    if e is not None:
        detail["exponential"] = {"removed_fit": e[0], "dark": e[1], "I0": math.exp(e[2]),
                                 "rate": e[3]}  # fmt: skip
    if lg is not None:
        detail["logarithmic"] = {"removed_fit": lg[0], "dark": lg[1], "a": lg[2], "b": lg[3]}
    if lg is None or (e is not None and e[0] >= lg[0]):
        rem, dark, a, b, corr = e
        coeffs = {"map": "exponential", "dark": dark, "I0": math.exp(a), "rate": b}
        text = f"data ≈ {dark:.4g} + {math.exp(a):.4g}·exp({b:.3g}·prediction)"
        detail["model"] = (
            "beer_lambert(path, I0, dark) with path = −rate·prediction: the data are "
            "intensities of what the model predicts as line integrals"
        )
    else:
        rem, dark, a, b, corr = lg
        coeffs = {"map": "logarithmic", "dark": dark, "a": a, "b": b}
        text = f"data ≈ {a:.4g} + {b:.4g}·log(prediction − {dark:.4g})"
        detail["model"] = "the data are logarithms of what the model predicts as intensities"
    return _Correction("beer_lambert", 3, corr, coeffs, text, detail)


# =============================================================================================
# the screen
# =============================================================================================
def _load(recon: Mapping[str, Any] | str | Path) -> dict[str, np.ndarray]:
    if isinstance(recon, str | Path):
        p = Path(recon)
        if not p.is_file():
            raise ScreeningError(f"{p} does not exist (the experiment stored no reconstruction)")
        with np.load(p, allow_pickle=False) as z:
            return {k: np.asarray(z[k]) for k in z.files}
    return {k: np.asarray(v) for k, v in recon.items()}


def _prepare(arrays: Mapping[str, np.ndarray], use_holdout: bool) -> _Data:
    y = np.asarray(arrays.get("data"), float)
    p = np.asarray(arrays.get("prediction"), float)
    if y.size == 0 or p.shape != y.shape:
        raise ScreeningError("the experiment has no prediction of the data's shape to screen")
    shape = y.shape
    fit = np.broadcast_to(np.asarray(arrays.get("fit", np.ones(shape)), bool), shape).copy()
    hold = np.zeros(shape, bool)
    if use_holdout and "holdout" in arrays:
        hold = np.broadcast_to(np.asarray(arrays["holdout"], bool), shape).copy()
    smap = np.asarray(arrays.get("sigma_map", np.zeros(0)), float)
    if smap.size == y.size:
        s = smap.reshape(shape)
    else:
        s = np.full(shape, float(np.asarray(arrays.get("sigma", 1.0), float)))
    w = np.where(np.isfinite(s) & (s > 0), 1.0 / np.where(s > 0, s, 1.0) ** 2, 0.0)
    valid = np.isfinite(y) & np.isfinite(p) & (w > 0)
    fit &= valid
    hold &= valid & ~fit
    if not fit.any():
        raise ScreeningError("no fitted entries with a finite residual")
    fill = float(np.median(p[valid])) if valid.any() else 0.0
    p_clean = np.where(np.isfinite(p), p, fill)
    r = np.where(valid, y - p_clean, 0.0)
    w = np.where(valid, w, 0.0)
    image_axes = [a for a in range(y.ndim) if shape[a] >= MIN_AXIS][-2:]
    sl = int(np.asarray(arrays.get("slice_axis", -1)))
    slice_axis = sl if 0 <= sl < y.ndim else None
    if slice_axis is None and y.ndim >= 1 and shape[0] >= MIN_AXIS:
        slice_axis = 0
    return _Data(y, p_clean, r, w, fit, hold, image_axes, slice_axis)


def _families(d: _Data) -> dict[str, Callable[[], _Correction | None]]:
    """The candidates that apply to the data's shape, in report order."""
    fam: dict[str, Callable[[], _Correction | None]] = {
        "gain_offset": lambda: _gain_offset(d),
        "poly2": lambda: _poly(d, 2),
        "poly3": lambda: _poly(d, 3),
    }
    n_fit = int(d.fit.sum())
    for a in range(d.ndim):
        n = d.shape[a]
        if 2 <= n <= MAX_SLICES and n_fit >= 4 * n:
            fam[f"slices_axis{a}"] = lambda a=a: _slices(d, a)
    for a in range(d.ndim):
        if not 2 <= d.shape[a] <= MAX_SLICES:
            continue
        # the border along the last other axis long enough (the detector of projections)
        others = [b for b in range(d.ndim) if b != a and d.shape[b] >= max(MIN_AXIS, 8)]
        if others:
            fam[f"border_axis{a}"] = lambda a=a, b=others[-1]: _border(d, a, b)
    if d.slice_axis is not None and d.shape[d.slice_axis] >= MIN_AXIS:
        fam["drift_poly"] = lambda: _drift(d, "poly")
        fam["drift_fourier"] = lambda: _drift(d, "fourier")
    if d.image_axes:
        fam["blur"] = lambda: _blur(d, d.image_axes, "blur")
        if len(d.image_axes) == 2:
            fam["blur_last"] = lambda: _blur(d, d.image_axes[-1:], "blur_last")
        fam["scatter"] = lambda: _scatter(d)
        if len(d.image_axes) == 2:
            fam["offset_surface"] = lambda: _surface(d, gain=False)
            fam["gain_surface"] = lambda: _surface(d, gain=True)
        fam["shift"] = lambda: _shift(d)
    if d.slice_axis is not None and d.ndim >= 2 and d.shape[d.slice_axis] >= MIN_AXIS:
        fam["shift_drift"] = lambda: _shift_drift(d)
        fam["lag"] = lambda: _lag(d)
    if d.image_axes:
        if len(d.image_axes) == 2:
            fam["support_hull"] = lambda: _support(d, "hull")
        fam["support_rows"] = lambda: _support(d, "rows")
        fam["support_radius"] = lambda: _support(d, "radius")
    fam["beer_lambert"] = lambda: _beer_lambert(d)
    return fam


def holdout_noise(k: int, n_fit: int, n_hold: int, chi_hold: float | None) -> float | None:
    """Standard error of a held-out removal fraction from fitting ``k`` coefficients.

    Fitted to ``n_fit`` entries, the coefficients carry noise that puts an energy of about
    ``E = n_hold·k/n_fit`` (in σ² units) into the prediction of the ``n_hold`` held-out entries;
    its cross term with their residual (of energy ``n_hold·χ²``) has a standard deviation of
    ``2·χ·sqrt(E)``. Relative to that residual energy: ``2·sqrt(k / (n_fit·n_hold)) / χ`` —
    small for a global gain on many entries, several percent for a gain per slice on a hundred
    held-out entries.
    """
    if not n_hold or not n_fit or not chi_hold or chi_hold <= 0:
        return None
    return 2.0 * math.sqrt(k / (n_fit * n_hold)) / chi_hold


def available(recon: Mapping[str, Any] | str | Path) -> list[str]:
    """The candidate names that apply to an experiment's data."""
    return list(_families(_prepare(_load(recon), True)))


def _select(names: list[str], wanted: Sequence[str] | None) -> list[str]:
    if not wanted:
        return names
    out: list[str] = []
    for w in wanted:
        w = str(w).strip()
        if not w:
            continue
        hit = [n for n in names if n == w or n.startswith(w)]
        if not hit:
            raise ScreeningError(
                f"no candidate matches {w!r}; the candidates for these data: {', '.join(names)}"
            )
        out += [n for n in hit if n not in out]
    return out


def screen(
    recon: Mapping[str, Any] | str | Path,
    candidates: Sequence[str] | None = None,
    *,
    holdout: bool = True,
    model_id: str | None = None,
) -> dict[str, Any]:
    """Screen candidate corrections on the residual of one experiment.

    Args:
        recon: the experiment's ``recon.npz`` (path) or its arrays (``data``, ``prediction``,
            ``fit``, ``holdout``, ``sigma`` or ``sigma_map``, optionally ``slice_axis``).
        candidates: names or prefixes of :data:`CANDIDATES` (``slices`` selects every
            ``slices_axis{a}``); default: every family that applies.
        holdout: evaluate on the held-out entries (``False``: report the fitted entries only).
        model_id: recorded in the result.

    Returns:
        ``{"model_id", "baseline", "candidates" (best first), "best", "ranking", "skipped",
        "caution", "seconds"}``; each candidate has ``name``, ``description``, ``n_coef``,
        ``removed_fit``, ``removed_holdout``, ``chance``, ``chi_fit_after``,
        ``chi_holdout_after``, ``share_of_excess``, ``coefficients`` and ``summary``.

    Raises:
        ScreeningError: no prediction, no fitted entries, or an unknown candidate.
    """
    t0 = time.perf_counter()
    d = _prepare(_load(recon), holdout)
    fam = _families(d)
    names = _select(list(fam), candidates)
    n_fit, n_hold = int(d.fit.sum()), int(d.hold.sum())
    chi_fit = math.sqrt(float(np.sum(d.w[d.fit] * d.r[d.fit] ** 2)) / n_fit)
    chi_hold = math.sqrt(float(np.sum(d.w[d.hold] * d.r[d.hold] ** 2)) / n_hold) if n_hold else None
    excess_fit = max(0.0, 1.0 - 1.0 / chi_fit**2) if chi_fit > 0 else 0.0
    excess_hold = max(0.0, 1.0 - 1.0 / chi_hold**2) if chi_hold else None
    rows: list[dict[str, Any]] = []
    skipped: dict[str, str] = {}
    for name in names:
        try:
            c = fam[name]()
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as e:
            skipped[name] = f"failed: {e}"
            continue
        if c is None:
            skipped[name] = "does not apply to these data (too short, no object or no range)"
            continue
        rf = _removed(d, c.corr, d.fit) or 0.0
        rh = _removed(d, c.corr, d.hold)
        chance = c.k / n_fit
        se = holdout_noise(c.k, n_fit, n_hold, chi_hold) if rh is not None else None
        row: dict[str, Any] = {
            "name": c.name,
            "description": c.description
            or CANDIDATES.get(c.name, CANDIDATES.get(c.name.rstrip("0123456789"), "")),
            "n_coef": c.k,
            "removed_fit": rf,
            "removed_holdout": rh,
            "holdout_se": se,
            "chance": chance,
            "chi_fit_after": chi_fit * math.sqrt(max(0.0, 1.0 - rf)),
            "chi_holdout_after": None
            if rh is None or chi_hold is None
            else chi_hold * math.sqrt(max(0.0, 1.0 - rh)),
            "share_of_excess": None,
            "summary": c.summary,
            "coefficients": c.coefficients,
        }
        if rh is not None and excess_hold and excess_hold > 0.01:
            row["share_of_excess"] = rh / excess_hold
        elif rh is None and excess_fit > 0.01:
            row["share_of_excess"] = (rf - chance) / excess_fit
        if c.detail:
            row["detail"] = c.detail
        gain = rh - (se or 0.0) if rh is not None else rf - chance  # a conservative estimate
        rows.append({"_gain": gain, "_key": gain - PARSIMONY * c.k, **row})
    rows.sort(key=lambda r: (-r["_key"], r["n_coef"], r["name"]))
    best = None
    if rows and rows[0]["_gain"] > 0.01:
        best = rows[0]["name"]
    for r in rows:
        r.pop("_key")
        r.pop("_gain")
    rule = (
        "held-out removal minus its noise (holdout_se, which grows with the number of "
        "coefficients) and 0.01 % per coefficient; coefficients fitted without the held-out "
        "entries"
        if n_hold
        else "fitted removal minus the chance level k/n_fit, minus 0.01 % per coefficient"
    )
    result = {
        "model_id": model_id,
        "baseline": {
            "n_fit": n_fit,
            "n_holdout": n_hold,
            "chi_fit": chi_fit,
            "chi_holdout": chi_hold,
            "max_removable_fit": excess_fit,
            "max_removable_holdout": excess_hold,
            "shape": list(d.shape),
            "image_axes": list(d.image_axes),
            "slice_axis": d.slice_axis,
        },
        "best": best,
        "verdict": _verdict(rows, best, n_hold > 0, chi_hold if n_hold else chi_fit),
        "ranking": rule,
        "candidates": rows,
        "skipped": skipped,
        "caution": CAUTION,
        "seconds": time.perf_counter() - t0,
    }
    warning = absorbed_warning(chi_fit, chi_hold)
    if warning:
        result["warning"] = warning
    return _sig(result)


def absorbed_warning(chi_fit: float, chi_hold: float | None) -> str | None:
    """A warning when the fitted residual is near the noise level but the held-out one is not:
    the field has absorbed the missing physics on the fitted entries, where a screen fits its
    coefficients, so the screen cannot see it there (a missing blur is the typical case)."""
    if chi_hold is None or not chi_fit <= 1.15 or not chi_hold >= max(1.25, 1.3 * chi_fit):
        return None
    return (
        f"the fitted residual is near the noise level (χ_fit {chi_fit:.3g}) but the held-out "
        f"residual is not (χ_holdout {chi_hold:.3g}): the field has absorbed the missing physics "
        "on the fitted entries, where a screen fits its coefficients, so this screen under-states "
        "it (a missing blur in particular); the gap between χ_fit and χ_holdout is the stronger "
        "evidence here — screen a model with a band-limiting mechanism instead"
    )


def _verdict(rows: list[dict[str, Any]], best: str | None, held: bool, chi: float | None) -> str:
    if not rows:
        return "no candidate could be fitted"
    key = "removed_holdout" if held else "removed_fit"
    where = "held-out" if held else "fitted"
    after = "chi_holdout_after" if held else "chi_fit_after"
    if best is None:
        return f"no candidate removes more than 1 % of the {where} misfit beyond chance"
    top = rows[0]
    text = (
        f"{top['name']} ({top['summary']}) removes {100 * top[key]:.1f} % of the {where} misfit"
        + (f" (χ {chi:.3g} → {top[after]:.3g})" if chi is not None and top[after] else "")
    )
    nxt = [r for r in rows[1:4] if r[key] is not None]
    if nxt:
        text += "; next: " + ", ".join(f"{r['name']} {100 * r[key]:.1f} %" for r in nxt)
    return text


def screen_markdown(result: Mapping[str, Any], limit: int = 12) -> str:
    """Markdown table of a :func:`screen` result (best first)."""
    from .notebook import markdown_table

    held = bool((result.get("baseline") or {}).get("n_holdout"))
    rows = []
    for r in list(result.get("candidates") or [])[:limit]:
        row = {
            "candidate": r["name"],
            "k": r["n_coef"],
            "removed fit %": None if r["removed_fit"] is None else round(100 * r["removed_fit"], 1),
        }
        if held:
            rh = r.get("removed_holdout")
            row["removed held-out %"] = None if rh is None else round(100 * rh, 1)
            row["χ_holdout after"] = r.get("chi_holdout_after")
        else:
            row["chance %"] = round(100 * r["chance"], 2)
            row["χ_fit after"] = r.get("chi_fit_after")
        row["fitted"] = r.get("summary", "")
        rows.append(row)
    return markdown_table(rows)


__all__ = [
    "CANDIDATES",
    "CAUTION",
    "ScreeningError",
    "absorbed_warning",
    "available",
    "holdout_noise",
    "screen",
    "screen_markdown",
]
