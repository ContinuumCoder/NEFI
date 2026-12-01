"""The noise level function of a measurement, estimated from the measurement alone.

On a task whose noise is not known, one global σ is a poor reference: structure in the data
inflates a stencil estimate, and the noise of most instruments depends on the signal (shot
noise; a log transform makes it largest where the signal is weakest). The noise level function
(NLF) is σ as a function of the local signal level; :meth:`NoiseLevelFunction.sigma_map` turns
it into a per-entry σ from the local level of the DATA, so it depends on no model and every
model, baseline and score of a recording shares it (:func:`nefi.scientist.runner.data_noise`).

Estimator (:func:`estimate_noise_level_function`, numpy only, deterministic):

1. For every axis with at least :data:`MIN_AXIS` samples: a difference along that axis that
   cancels smooth structure (:data:`STENCILS`): the 7-point sixth difference
   ``(1, −6, 15, −20, 15, −6, 1)/sqrt(924)`` on axes of at least 32 samples, the 5-point fourth
   difference ``(1, −4, 6, −4, 1)/sqrt(70)`` on axes of at least 16, the 3-point second
   difference ``(1, −2, 1)/sqrt(6)`` otherwise (unit variance for white noise of unit σ), with
   the mean of the data over the stencil as the level, wherever the stencil is observed.
2. The entries are binned by level into quantile bins of the levels pooled over the axes:
   ``min(12, n // 256)`` bins for ``n`` entries per axis (8 to 12 when every bin has at least
   :data:`MIN_PER_BIN` entries, fewer otherwise).
3. In each bin and for each axis σ is the MAD estimate ``1.4826·median|d − median(d)|``, and
   the bin takes the MINIMUM over the axes: the axis along which the signal is smoothest is the
   least contaminated by structure.
4. The per-bin values are smoothed by a running median over 3 bins and interpolated linearly in
   the level, extrapolated as constants beyond the first and last bin. Integer-valued data never
   go below the quantization noise 1/sqrt(12).
5. Flatness test: with the relative standard error of a MAD estimate from ``n`` Gaussian
   samples, ``1.17/sqrt(n)``, the per-bin values are compared with their weighted mean;
   ``Σ ((σ_b − σ̄)/se_b)² ≤ dof + 3·sqrt(2·dof)`` (``dof`` = bins − 1, a 3σ chi-square bound)
   means the curve is flat within its own uncertainty, and the map is the constant σ of all
   entries in one bin (minimum over the axes).
6. Data too small for binning (no axis of :data:`MIN_AXIS` samples, or fewer than
   :data:`MIN_PER_BIN` entries per axis) fall back to nefi's global estimate
   (:func:`nefi.auto.estimate_noise`), a constant map.

The estimate is an upper bound where the signal has structure finer than the sampling (edges,
fringes, projections of small features): a difference stencil cannot tell such structure from
noise, and the minimum over the axes only removes it when one axis is smooth there.

Example::

    nlf = estimate_noise_level_function(y, observed)
    nlf.levels, nlf.sigmas          # the curve
    smap = nlf.sigma_map(y, observed)   # per-entry σ, the shape of y
    nlf.global_rms                   # RMS of the map over the observed entries
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: axes shorter than this give no differences
MIN_AXIS = 8
#: entries per bin of the binned estimate (fewer bins when there are fewer entries)
MIN_PER_BIN = 256
#: at most this many level bins
MAX_BINS = 12
#: an axis contributes to a bin with at least this many entries in it
MIN_AXIS_PER_BIN = 64
#: the MAD scale of Gaussian noise
MAD_SCALE = 1.482602218505602
#: relative standard error of a MAD σ from n Gaussian samples: MAD_SE / sqrt(n)
MAD_SE = 1.17
#: the flatness test accepts a chi-square up to dof + FLAT_Z·sqrt(2·dof)
FLAT_Z = 3.0
#: σ of the quantization noise of integer-valued data
QUANTIZATION_SIGMA = 1.0 / math.sqrt(12.0)
#: σ never falls below this fraction of the median of the curve (a constant region has MAD 0)
REL_FLOOR = 1e-3
#: the difference stencil of an axis: (minimum length, coefficients), the first that fits; the
#: sixth and fourth differences cancel smooth structure (polynomials up to degree 5 and 3)
#: better than the second difference; each is divided by the norm of its coefficients
#: (sqrt(924), sqrt(70), sqrt(6)) so white noise of unit σ gives unit variance
STENCILS: tuple[tuple[int, tuple[float, ...]], ...] = (
    (32, (1.0, -6.0, 15.0, -20.0, 15.0, -6.0, 1.0)),
    (16, (1.0, -4.0, 6.0, -4.0, 1.0)),
    (MIN_AXIS, (1.0, -2.0, 1.0)),
)
#: estimator name
ESTIMATOR = "noise level function (MAD of higher-order differences, minimum over axes)"


def _mad(d: np.ndarray) -> float:
    return MAD_SCALE * float(np.median(np.abs(d - np.median(d)))) if d.size else math.nan


def _shift(a: np.ndarray, axis: int, s: int) -> np.ndarray:
    """``a`` moved by ``s`` along ``axis`` with the ends replicated."""
    n = a.shape[axis]
    idx = np.clip(np.arange(n) + s, 0, n - 1)
    return np.take(a, idx, axis=axis)


def _axes(shape: Sequence[int]) -> list[int]:
    return [a for a, n in enumerate(shape) if int(n) >= MIN_AXIS]


def stencil(n: int) -> np.ndarray:
    """The difference stencil of an axis of ``n`` samples (:data:`STENCILS`)."""
    for min_n, coeffs in STENCILS:
        if n >= min_n:
            return np.asarray(coeffs, dtype=float)
    return np.asarray(STENCILS[-1][1], dtype=float)


def _second_differences(y: np.ndarray, obs: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """``(d / ‖c‖, level)`` along ``axis`` with the stencil ``c`` of :func:`stencil`, where every
    entry of the stencil is observed; the level is the mean of the data over the stencil."""
    n = y.shape[axis]
    c = stencil(n)
    m = c.size
    d = np.zeros(1)
    level = np.zeros(1)
    ok = np.ones(1, bool)
    for k, ck in enumerate(c):
        idx = np.arange(k, n - m + 1 + k)
        part = np.take(y, idx, axis=axis)
        d = d + ck * part
        level = level + part / m
        ok = ok & np.take(obs, idx, axis=axis)
    d = d / math.sqrt(float(np.sum(c**2)))
    return d[ok], level[ok]


def local_level(y: np.ndarray, observed: np.ndarray, axes: Sequence[int]) -> np.ndarray:
    """The local signal level of every entry: the mean of the observed entries among it and its
    neighbours along ``axes`` (ends replicated); the entry itself where none is observed."""
    num = np.zeros(y.shape)
    den = np.zeros(y.shape)
    yv = np.where(observed, y, 0.0)
    ov = observed.astype(float)
    for a in axes:
        for s in (-1, 0, 1):
            num += _shift(yv, a, s)
            den += _shift(ov, a, s)
    if not axes:
        return y.astype(float)
    return np.where(den > 0, num / np.maximum(den, 1.0), y)


@dataclass
class NoiseLevelFunction:
    """σ as a function of the local signal level (see the module docstring).

    Attributes:
        levels: the level of every bin (median of its levels), increasing.
        sigmas: σ at every level, after smoothing and floors (the curve).
        raw_sigmas: the per-bin minimum over the axes before smoothing.
        counts: entries per bin (of the axis that gave the minimum).
        constant: the map is constant (flat curve, one bin or the fallback).
        sigma_constant: the constant σ (all entries in one bin; the fallback's global value).
        estimator: name of the method that produced the curve.
        fallback: the data were too small for binning: nefi's global estimate, constant.
        axes: the axes whose differences were used.
        integer: the data are integer-valued (σ ≥ 1/sqrt(12)).
        flatness: the flatness test (``chi2``, ``threshold``, ``dof``; empty when not run).
        global_rms: RMS of the map over the observed entries of the data it was fitted to.
    """

    levels: np.ndarray
    sigmas: np.ndarray
    raw_sigmas: np.ndarray
    counts: np.ndarray
    constant: bool
    sigma_constant: float
    estimator: str
    axes: list[int] = field(default_factory=list)
    integer: bool = False
    flatness: dict[str, float] = field(default_factory=dict)
    global_rms: float = math.nan
    fallback: bool = False

    def sigma_at(self, level: Any) -> np.ndarray:
        """σ at ``level`` (linear interpolation, constant beyond the ends)."""
        lv = np.asarray(level, dtype=float)
        if self.constant or self.levels.size < 2:
            return np.full(lv.shape, float(self.sigma_constant))
        return np.interp(lv, self.levels, self.sigmas)

    def sigma_map(self, y: Any, observed: Any = None) -> np.ndarray:
        """Per-entry σ of ``y`` (the shape of ``y``) from the local level of the data."""
        a = np.asarray(y, dtype=float)
        if self.constant or self.levels.size < 2:
            return np.full(a.shape, float(self.sigma_constant))
        obs = _observed(a, observed)
        return self.sigma_at(local_level(a, obs, _axes(a.shape)))

    def rows(self) -> list[dict[str, float]]:
        """The curve as ``[{"level", "sigma", "n"}]`` (the rows ``*_from_levels`` read)."""
        if self.constant or self.levels.size < 2:
            n = int(self.counts.sum()) if self.counts.size else 0
            lv = float(np.median(self.levels)) if self.levels.size else 0.0
            return [{"level": lv, "sigma": float(self.sigma_constant), "n": n}]
        return [
            {"level": float(lv), "sigma": float(s), "n": int(n)}
            for lv, s, n in zip(self.levels, self.sigmas, self.counts)
        ]

    def summary(self) -> dict[str, Any]:
        """A JSON-ready description: estimator, constant flag, levels, sigmas, counts, RMS."""
        out: dict[str, Any] = {
            "estimator": self.estimator,
            "constant": bool(self.constant),
            "levels": [float(v) for v in self.levels],
            "sigmas": [float(v) for v in self.sigmas],
            "n": [int(v) for v in self.counts],
            "global_rms": float(self.global_rms),
        }
        if self.constant:
            out["sigma"] = float(self.sigma_constant)
        if self.integer:
            out["integer_floor"] = QUANTIZATION_SIGMA
        if self.flatness:
            out["flatness"] = dict(self.flatness)
        return out

    @property
    def source(self) -> str:
        """The ``sigma_source`` text of evidence that uses the map."""
        if self.constant:
            return f"estimated ({self.estimator}; constant)"
        return f"estimated ({self.estimator}; {self.levels.size} levels, per entry)"


def _observed(y: np.ndarray, observed: Any) -> np.ndarray:
    obs = np.ones(y.shape, bool) if observed is None else np.asarray(observed) > 0.5
    return np.broadcast_to(obs, y.shape) & np.isfinite(y)


def _fallback(y: np.ndarray, obs: np.ndarray, integer: bool) -> NoiseLevelFunction:
    """nefi's global estimate as a constant map (data too small for binning)."""
    import torch

    from ..auto import estimate_noise
    from ..measurement import Measurement

    probe = Measurement(
        torch.as_tensor(np.where(np.isfinite(y), y, 0.0), dtype=torch.float32),
        mask=torch.as_tensor(obs, dtype=torch.float32),
    )
    sigma = float(estimate_noise(probe, store=True))
    method = str(probe.meta.get("noise_estimator", "auto"))
    if integer:
        sigma = max(sigma, QUANTIZATION_SIGMA)
    level = float(np.median(y[obs])) if obs.any() else 0.0
    return NoiseLevelFunction(
        levels=np.array([level]),
        sigmas=np.array([sigma]),
        raw_sigmas=np.array([sigma]),
        counts=np.array([int(obs.sum())]),
        constant=True,
        sigma_constant=sigma,
        estimator=f"global {method} (too few entries for a noise level function)",
        integer=integer,
        global_rms=sigma,
        fallback=True,
    )


def _running_median3(v: np.ndarray) -> np.ndarray:
    if v.size < 3:
        return v.copy()
    p = np.concatenate([v[:1], v, v[-1:]])
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)


def estimate_noise_level_function(
    y: Any,
    observed: Any = None,
    *,
    integer: bool | None = None,
    max_bins: int = MAX_BINS,
    min_per_bin: int = MIN_PER_BIN,
) -> NoiseLevelFunction:
    """Estimate the noise level function of ``y`` from ``y`` alone (module docstring).

    Args:
        y: the measurement (real; complex data as stacked real and imaginary parts).
        observed: the entries to use (default: all finite entries).
        integer: the data are integer-valued (default: detected from the observed values).
        max_bins: at most this many level bins.
        min_per_bin: entries per bin (and per axis) needed for binning.

    Returns:
        A :class:`NoiseLevelFunction`; its ``global_rms`` is the RMS of its map over the
        observed entries of ``y``.
    """
    a = np.asarray(y, dtype=float)
    obs = _observed(a, observed)
    vals = a[obs]
    if integer is None:
        integer = bool(vals.size and np.all(np.abs(vals - np.round(vals)) < 1e-6))
    axes = _axes(a.shape)
    per_axis = {ax: _second_differences(a, obs, ax) for ax in axes}
    sizes = [d.size for d, _ in per_axis.values()]
    if not axes or min(sizes) < min_per_bin:
        return _fallback(a, obs, bool(integer))
    n_bins = min(int(max_bins), min(sizes) // int(min_per_bin))
    # the constant estimate: every entry in one bin, the smoothest axis
    sigma_all = min(_mad(d) for d, _ in per_axis.values())
    pooled = np.concatenate([lv for _, lv in per_axis.values()])
    edges = np.unique(np.quantile(pooled, np.linspace(0.0, 1.0, n_bins + 1)))
    levels, raw, counts = [], [], []
    if n_bins >= 2 and edges.size >= 3:
        nb = edges.size - 1
        for b in range(nb):
            best: tuple[float, int] | None = None
            for d, lv in per_axis.values():
                last = b == nb - 1
                sel = (lv >= edges[b]) & ((lv <= edges[b + 1]) if last else (lv < edges[b + 1]))
                n = int(sel.sum())
                if n < MIN_AXIS_PER_BIN:
                    continue
                s = _mad(d[sel])
                if best is None or s < best[0]:
                    best = (s, n)
            if best is None:
                continue
            last = b == nb - 1
            psel = (pooled >= edges[b]) & (
                (pooled <= edges[b + 1]) if last else (pooled < edges[b + 1])
            )
            levels.append(float(np.median(pooled[psel])))
            raw.append(best[0])
            counts.append(best[1])
    floor = QUANTIZATION_SIGMA if integer else 0.0
    if len(levels) < 2:
        sigma = max(sigma_all, floor)
        out = NoiseLevelFunction(
            levels=np.array([float(np.median(pooled))]),
            sigmas=np.array([sigma]),
            raw_sigmas=np.array([sigma_all]),
            counts=np.array([min(sizes)]),
            constant=True,
            sigma_constant=sigma,
            estimator=ESTIMATOR,
            axes=axes,
            integer=bool(integer),
        )
    else:
        lv_arr, raw_arr, n_arr = np.array(levels), np.array(raw), np.array(counts)
        sm = _running_median3(raw_arr)
        positive = sm[sm > 0]
        rel = REL_FLOOR * float(np.median(positive)) if positive.size else 0.0
        sm = np.maximum(sm, max(floor, rel, 1e-300))
        # flat within its own uncertainty: a chi-square of the per-bin values about their mean
        test = np.maximum(raw_arr, sm)  # the floors keep a bin of MAD 0 testable
        se = MAD_SE * test / np.sqrt(n_arr)
        w = 1.0 / se**2
        mean = float(np.sum(w * test) / np.sum(w))
        chi2 = float(np.sum(((test - mean) / se) ** 2))
        dof = raw_arr.size - 1
        threshold = dof + FLAT_Z * math.sqrt(2.0 * dof)
        flat = chi2 <= threshold
        sigma_c = max(sigma_all, floor, rel)
        out = NoiseLevelFunction(
            levels=lv_arr,
            sigmas=sm,
            raw_sigmas=raw_arr,
            counts=n_arr,
            constant=bool(flat),
            sigma_constant=sigma_c,
            estimator=ESTIMATOR,
            axes=axes,
            integer=bool(integer),
            flatness={"chi2": chi2, "threshold": threshold, "dof": float(dof)},
        )
    if not out.sigma_constant > 0:  # no noise visible at all (a constant record)
        return _fallback(a, obs, bool(integer))
    smap = out.sigma_map(a, obs)
    out.global_rms = float(np.sqrt(np.mean(smap[obs] ** 2))) if obs.any() else math.nan
    return out


__all__ = [
    "ESTIMATOR",
    "MAX_BINS",
    "MIN_AXIS",
    "MIN_PER_BIN",
    "QUANTIZATION_SIGMA",
    "NoiseLevelFunction",
    "estimate_noise_level_function",
    "local_level",
]
