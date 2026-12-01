"""The evidence packet: what one experiment says about a forward model.

An experiment inverts the measurement with a candidate model while a deterministic subset of the
observed entries is held out of the fit. :func:`compute_evidence` then measures

* **data fit against the noise floor** — ``χ = RMSE / σ`` on the fitted and on the held-out
  entries (``σ`` known, or estimated from the data; for ``NOISE = "poisson"`` the per-entry
  Poisson standard deviation ``sqrt(prediction)``; for a signal-dependent ``NOISE`` dict the
  per-entry σ of the prediction, ``a + b·|prediction|`` or ``sqrt(gain·max(prediction, 0) +
  read²)``, :func:`noise_sigma`), and ``sigma_data``, the noise level of the data themselves
  (known or estimated, the same for every model) for comparison; with a hold-out of whole
  slices (projections, frames) also χ of every slice along that axis (``chi_slices``), so
  ``chi_holdout`` measures the prediction of slices the fit never saw. On a task whose noise is
  not known every χ, the residual statistics, the score and the acceptance use the shared noise
  map of the data instead (``shared_sigma``; :mod:`nefi.scientist.noise`), and the χ under the
  model's own ``NOISE`` is reported beside it (``chi_*_own_noise``);
* **residual structure** (:class:`ResidualStats`, residual ``r = y − prediction`` in units of
  ``σ`` on the fitted entries) — moments, lag-1 autocorrelation along every axis, the energy
  fraction below a quarter of the Nyquist frequency relative to white noise, the correlation
  with the prediction, the trend of the residual magnitude with the prediction, the energy near
  strong edges of the prediction, and a per-intensity breakdown;
* **parameter estimates** in natural units, which ones lie within 5 % of a bracket edge, and
  their sensitivity (relative change of the data misfit for ±10 % of each value with the field
  fixed; not meaningful for parameters near zero).

Selection score (lower is better) and acceptance rule::

    score    = |ln χ_holdout| + 0.5 · structure_score + 0.02 · n_params   (χ_fit without hold-out)
    accepted = 0.8 <= χ_holdout <= 1.25  and  structure_score < 0.15

``structure_score = 1 − (1 − a)(1 − b)``: ``a`` is the largest ``|lag-1 autocorrelation|`` over
the axes minus its white-noise 2σ band ``2/sqrt(n_pairs)`` (clipped to [0, 1]); ``b`` is the
excess low-frequency fraction ``(f − f_white)/(1 − f_white)`` (clipped to [0, 1]). A white
residual scores ≈ 0. The verdict uses the noise-floor bands of :func:`nefi.quick_report`.

The best model (:func:`best_packet`) is the accepted model with the lowest score, else the
lowest score; with the ``misfit_only`` evidence mode, which withholds the hold-out, the residual
structure, the score and the acceptance, it is the model whose χ_fit is closest to 1
(:func:`misfit_rank`).

The module also draws the figures of an experiment (panel, residual spectrum, fit curve) and the
data thumbnails of ``inspect_data``; data with more than two axes are shown as their first,
middle and last slice along the leading axis. matplotlib is imported only when a figure is drawn.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any

import numpy as np

#: acceptance band of χ (hold-out, or fit without hold-out)
ACCEPT_CHI: tuple[float, float] = (0.8, 1.25)
#: acceptance threshold of the residual structure score
ACCEPT_STRUCTURE = 0.15
#: weights of the selection score
SCORE_WEIGHTS = {"structure": 0.5, "n_params": 0.02}
#: relative score improvement below which an accepted best model ends the loop
IMPROVEMENT_STOP = 0.02
#: residual statistics need axes at least this long
MIN_AXIS = 4
#: low-frequency boundary as a fraction of the Nyquist frequency
LOW_FREQ = 0.25
#: largest width (px) of the figures sent to a language model
FIGURE_WIDTH_PX = 768
#: the evidence modes: everything, or the fit on the fitted entries only
EVIDENCE_MODES: tuple[str, ...] = ("full", "misfit_only")
#: how :func:`best_packet` chose the best model
BEST_RULES: dict[str, str] = {
    "accepted": "lowest score among the accepted models",
    "score": "lowest score (no model is accepted)",
    "misfit_only": "χ_fit closest to 1 (|ln χ_fit| + 0.02 per parameter)",
    "none": "no successful experiment yet",
}
#: per-slice statistics of ``inspect_data`` cover at most this many slices
MAX_FRAMES = 64
#: the agent view lists the χ of every fitted slice up to this many slices (else a summary)
MAX_SLICES_LISTED = 24
#: per-entry σ of a signal-dependent noise model never falls below this fraction of its median
#: over the fitted entries (a prediction or datum at zero would give σ = 0)
SIGMA_FLOOR = 1e-3


def noise_sigma(noise: Mapping[str, Any], level: Any, *, floor: float | None = None) -> np.ndarray:
    """Per-entry σ of a signal-dependent noise model at the signal ``level``.

    ``{"kind": "affine", "a": a, "b": b}``: ``σ = a + b·|level|``;
    ``{"kind": "poisson_gaussian", "gain": g, "read": r}``: ``σ² = g·max(level, 0) + r²``.
    Entries are floored at ``floor`` (default: :data:`SIGMA_FLOOR` × the median σ, at least
    1e-12), so a zero prediction cannot give σ = 0.

    Example::

        noise_sigma({"kind": "affine", "a": 2.0, "b": 0.01}, np.array([0.0, 1000.0]))  # [2, 12]
    """
    v = _np64(level)
    kind = str(noise.get("kind"))
    if kind == "affine":
        s = float(noise["a"]) + float(noise["b"]) * np.abs(v)
    elif kind == "poisson_gaussian":
        s = np.sqrt(float(noise["gain"]) * np.maximum(v, 0.0) + float(noise["read"]) ** 2)
    else:
        raise ValueError(f"unknown signal-dependent noise model {noise!r}")
    if floor is None:
        med = float(np.median(s)) if s.size else 0.0
        floor = max(SIGMA_FLOOR * med, 1e-12)
    return np.maximum(s, float(floor))


def _noise_text(noise: Mapping[str, Any]) -> str:
    kind = str(noise.get("kind"))
    if kind == "affine":
        return (
            f"affine σ = a + b·|prediction| per entry (a = {noise['a']:.4g}, b = {noise['b']:.4g})"
        )
    return (
        "poisson_gaussian σ² = gain·max(prediction, 0) + read² per entry "
        f"(gain = {noise['gain']:.4g}, read = {noise['read']:.4g})"
    )


def sigma_map(
    noise_model: str | float,
    pred: Any,
    sigma: float,
    fit: Any = None,
    *,
    noise_params: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, float, str | None]:
    """Per-entry σ of the χ values for a model's noise: ``(σ map, representative σ, source)``.

    ``"poisson"``: ``sqrt(prediction)`` (floored at 0.1 % of the mean fitted level);
    ``"affine"`` / ``"poisson_gaussian"``: :func:`noise_sigma` of the prediction with
    ``noise_params``; anything else: the constant ``sigma``. The representative σ is the
    Poisson ``sqrt(mean prediction)`` or the RMS of the map over the ``fit`` entries; ``source``
    replaces the packet's ``sigma_source`` (``None``: keep it).
    """
    pr = _np64(pred)
    fit_m = np.ones(pr.shape, bool) if fit is None else _mask(fit, pr.shape)
    kind = str(noise_model)
    if kind == "poisson":
        level = float(np.mean(np.abs(pr[fit_m]))) if fit_m.any() else 1.0
        s = np.sqrt(np.maximum(pr, max(1e-6, 1e-3 * level)))
        rep = float(np.sqrt(max(np.mean(np.maximum(pr[fit_m], 0.0)), 1e-12)))
        return s, rep, "poisson (sqrt of the prediction, per entry)"
    if kind in ("affine", "poisson_gaussian"):
        params = {"kind": kind, **dict(noise_params or {})}
        raw = noise_sigma(params, pr, floor=1e-300)
        med = float(np.median(raw[fit_m])) if fit_m.any() else float(np.median(raw))
        s = np.maximum(raw, max(SIGMA_FLOOR * med, 1e-12))
        rep = float(np.sqrt(np.mean(s[fit_m] ** 2))) if fit_m.any() else float(np.mean(s))
        return s, rep, _noise_text(params)
    return np.full(pr.shape, float(sigma)), float(sigma), None


def noise_label_text(noise_model: str | float, sigma: float) -> str:
    """A model's own constant-σ noise in words (``"gaussian (σ = 2.5)"``)."""
    return f"{noise_model} (σ = {float(sigma):.4g})"


def slice_chi(
    r: np.ndarray, s_map: np.ndarray, obs: np.ndarray, hold: np.ndarray, axis: int
) -> list[dict[str, Any]]:
    """χ = RMS(r / σ) of every slice along ``axis`` over its observed entries, with ``rmse``,
    the number of entries ``n`` and whether the slice is held out (any held-out entry)."""
    ax = int(axis) % r.ndim
    out = []
    for k in range(r.shape[ax]):
        sl = [slice(None)] * r.ndim
        sl[ax] = k
        sl = tuple(sl)
        m = obs[sl]
        n = int(m.sum())
        rk = r[sl][m]
        entry: dict[str, Any] = {
            "index": k,
            "held_out": bool(hold[sl].any()),
            "n": n,
            "chi": float(np.sqrt(np.mean((rk / s_map[sl][m]) ** 2))) if n else None,
            "rmse": float(np.sqrt(np.mean(rk**2))) if n else None,
        }
        out.append(entry)
    return out


def _f(v: Any) -> float | None:
    """Plain float, ``None`` for missing or non-finite values."""
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _np64(a: Any) -> np.ndarray:
    try:
        import torch

        if torch.is_tensor(a):
            a = a.detach().cpu()
            if a.is_complex():
                a = torch.view_as_real(a)
            a = a.double().numpy()
    except ImportError:  # pragma: no cover - torch is a hard dependency of nefi
        pass
    return np.asarray(a, dtype=np.float64)


def _mask(mask: Any, shape: tuple[int, ...]) -> np.ndarray:
    if mask is None:
        return np.ones(shape, dtype=bool)
    m = _np64(mask) > 0.5
    return np.broadcast_to(m, shape).copy()


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return 0.0
    sa, sb = a.std(), b.std()
    if sa <= 0 or sb <= 0:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def _round(v: Any, digits: int = 4) -> Any:
    """Round floats (recursively) to ``digits`` significant digits for compact agent views."""
    if isinstance(v, Mapping):
        return {k: _round(x, digits) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_round(x, digits) for x in v]
    if isinstance(v, float):
        if not math.isfinite(v) or v == 0:
            return v if math.isfinite(v) else None
        return float(f"{v:.{digits}g}")
    return v


# =============================================================================================
# statistics
# =============================================================================================
@dataclass
class ResidualStats:
    """Residual ``r = y − prediction`` in units of σ on the fitted entries.

    Attributes:
        n: number of fitted entries.
        mean, std, skew, kurtosis: moments (``kurtosis`` is the excess kurtosis).
        frac_beyond_3sigma: fraction of ``|r| > 3σ`` (0.0027 for Gaussian noise).
        lag1_autocorr: normalized lag-1 autocorrelation along each axis (``None`` for axes
            shorter than 4).
        low_freq_fraction: residual energy below a quarter of the Nyquist frequency.
        low_freq_white: the same fraction for white noise on this grid.
        low_freq_excess: ``(fraction − white) / (1 − white)`` clipped to [0, 1].
        corr_with_prediction: correlation of the residual with the prediction (gain errors,
            nonlinearities).
        variance_trend: correlation of ``|r|`` with the prediction (noise growing with the
            signal, e.g. Poisson).
        edge_ratio: mean ``r²`` on the 10 % strongest gradients of the prediction over the mean
            elsewhere (≈ 1 for white noise; ≫ 1 for blur or geometry errors).
        by_prediction: per prediction-quintile ``{"pred": [lo, hi], "mean", "rms", "n"}``.
        structure_score: in [0, 1], 0 = white (see the module docstring).
    """

    n: int = 0
    mean: float = 0.0
    std: float = 0.0
    skew: float = 0.0
    kurtosis: float = 0.0
    frac_beyond_3sigma: float = 0.0
    lag1_autocorr: list[float | None] = dc_field(default_factory=list)
    low_freq_fraction: float | None = None
    low_freq_white: float | None = None
    low_freq_excess: float = 0.0
    corr_with_prediction: float | None = None
    variance_trend: float | None = None
    edge_ratio: float | None = None
    by_prediction: list[dict[str, Any]] = dc_field(default_factory=list)
    structure_score: float = 0.0


@dataclass
class FieldStats:
    """Summary of the reconstructed field."""

    min: float = 0.0
    max: float = 0.0
    mean: float = 0.0
    std: float = 0.0
    sparsity: float = 0.0  # fraction of |x| <= 1e-3 · max|x|
    tv: float = 0.0  # mean absolute difference between neighbours, summed over axes
    dynamic_range: float = 1.0  # p99 / p1 of |x|


#: the key of ``RunStats.decisions`` that says an early stop returned to the best state it measured
BEST_STATE_DECISION = "early_stop"
#: the decisions of a run the agent sees (``EvidencePacket.agent_view``), in this order
SHOWN_DECISIONS = ("representation", "noise", "init", "curriculum", BEST_STATE_DECISION)


@dataclass
class RunStats:
    """How the inversion went."""

    steps: int = 0
    seconds: float = 0.0  # optimization
    setup_seconds: float = 0.0  # problem construction (dry run, initial scale, weights)
    peak_mem_mb: float | None = None
    stop: list[str] = dc_field(default_factory=list)  # stop reason of each stage
    loss_curve: list[float] = dc_field(default_factory=list)  # data loss, downsampled
    loss_steps: list[int] = dc_field(default_factory=list)
    device: str = ""
    budget_steps: int | None = None
    decisions: dict[str, str] = dc_field(default_factory=dict)  # nefi's automatic decisions


def _slices(ndim: int, axis: int, start: int | None, stop: int | None) -> tuple[slice, ...]:
    s = [slice(None)] * ndim
    s[axis] = slice(start, stop)
    return tuple(s)


def _freq_grid(shape: Sequence[int]) -> np.ndarray:
    """``|f| / f_Nyquist`` on the FFT grid of ``shape``."""
    grids = np.meshgrid(*[np.fft.fftfreq(n) / 0.5 for n in shape], indexing="ij")
    return np.sqrt(sum(g**2 for g in grids))


def _spectrum(zc: np.ndarray, axes: list[int]) -> np.ndarray:
    p = np.abs(np.fft.fftn(zc, axes=axes)) ** 2
    other = tuple(a for a in range(zc.ndim) if a not in axes)
    return p.mean(axis=other) if other else p


def residual_stats(
    residual: Any,
    mask: Any = None,
    *,
    sigma: Any = 1.0,
    prediction: Any = None,
    min_axis: int = MIN_AXIS,
) -> ResidualStats:
    """Residual statistics on the entries where ``mask`` is true.

    Args:
        residual: ``y − prediction`` (any shape).
        mask: entries to use (default: all).
        sigma: noise standard deviation (scalar or per entry); the statistics are in its units.
        prediction: the model prediction (enables the prediction-based diagnostics).
        min_axis: axes shorter than this are treated as batch axes.

    Example::

        rng = np.random.default_rng(0)
        assert residual_stats(rng.standard_normal((32, 32))).structure_score < 0.15
    """
    r = _np64(residual)
    m = _mask(mask, r.shape)
    s = np.broadcast_to(_np64(sigma), r.shape)
    z = np.where(m, r / np.where(s > 0, s, 1.0), 0.0)
    n = int(m.sum())
    out = ResidualStats(n=n, lag1_autocorr=[None] * r.ndim)
    if n < 2:
        return out
    zf = z[m]
    mean, std = float(zf.mean()), float(zf.std())
    out.mean, out.std = mean, std
    if std > 0:
        zs = (zf - mean) / std
        out.skew = float(np.mean(zs**3))
        out.kurtosis = float(np.mean(zs**4) - 3.0)
    out.frac_beyond_3sigma = float(np.mean(np.abs(zf) > 3.0))
    zc = np.where(m, z - mean, 0.0)
    lag_terms = []
    for a in range(r.ndim):
        if r.shape[a] < min_axis:
            continue
        s0, s1 = _slices(r.ndim, a, 0, -1), _slices(r.ndim, a, 1, None)
        v = m[s0] & m[s1]
        n_pairs = int(v.sum())
        if n_pairs < 8:
            continue
        x0, x1 = zc[s0][v], zc[s1][v]
        den = math.sqrt(float((x0**2).sum()) * float((x1**2).sum()))
        lag = float((x0 * x1).sum()) / den if den > 0 else 0.0
        out.lag1_autocorr[a] = lag
        lag_terms.append(max(0.0, abs(lag) - 2.0 / math.sqrt(n_pairs)))
    a_term = min(1.0, max(lag_terms, default=0.0))
    axes = [a for a in range(r.ndim) if r.shape[a] >= min_axis]
    b_term = 0.0
    if axes:
        p = _spectrum(zc, axes)
        rho = _freq_grid([r.shape[a] for a in axes])
        nondc = rho > 0
        low = (rho <= LOW_FREQ) & nondc
        total = float(p[nondc].sum())
        white = float(low.sum()) / max(1, int(nondc.sum()))
        frac = float(p[low].sum()) / total if total > 0 else 0.0
        out.low_freq_fraction, out.low_freq_white = frac, white
        if white < 1.0:
            b_term = float(np.clip((frac - white) / (1.0 - white), 0.0, 1.0))
        out.low_freq_excess = b_term
    out.structure_score = float(1.0 - (1.0 - a_term) * (1.0 - b_term))
    if prediction is not None:
        pr = np.broadcast_to(_np64(prediction), r.shape)
        pf = pr[m]
        out.corr_with_prediction = _corr(zf, pf)
        out.variance_trend = _corr(np.abs(zf), pf)
        edges = np.unique(np.quantile(pf, np.linspace(0.0, 1.0, 6)))
        if edges.size < 2:
            edges = np.array([edges[0], edges[0]])
        idx = np.clip(np.searchsorted(edges, pf, side="right") - 1, 0, edges.size - 2)
        bins = []
        for b in range(edges.size - 1):
            sel = idx == b
            if sel.any():
                zz = zf[sel]
                bins.append(
                    {
                        "pred": [float(edges[b]), float(edges[b + 1])],
                        "mean": float(zz.mean()),
                        "rms": float(np.sqrt(np.mean(zz**2))),
                        "n": int(sel.sum()),
                    }
                )
        out.by_prediction = bins
        if axes:
            grads = np.gradient(pr, axis=axes) if len(axes) > 1 else [np.gradient(pr, axis=axes[0])]
            g = np.sqrt(sum(gi**2 for gi in grads))[m]
            thr = float(np.quantile(g, 0.9))
            edge = g >= thr if thr > 0 else g > 0
            if edge.any() and (~edge).any():
                den = float(np.mean(zf[~edge] ** 2))
                out.edge_ratio = float(np.mean(zf[edge] ** 2)) / den if den > 0 else None
            else:
                out.edge_ratio = 1.0
    return out


def field_stats(x: Any) -> FieldStats:
    """Range, sparsity, total variation and dynamic range of a reconstruction."""
    a = _np64(x)
    if a.size == 0:
        return FieldStats()
    ab = np.abs(a)
    mx = float(ab.max())
    tv = 0.0
    for ax in range(a.ndim):
        if a.shape[ax] > 1:
            tv += float(np.mean(np.abs(np.diff(a, axis=ax))))
    p1, p99 = (float(v) for v in np.percentile(ab, [1, 99]))
    return FieldStats(
        min=float(a.min()),
        max=float(a.max()),
        mean=float(a.mean()),
        std=float(a.std()),
        sparsity=float(np.mean(ab <= 1e-3 * mx)) if mx > 0 else 1.0,
        tv=tv,
        dynamic_range=p99 / max(p1, 1e-6 * p99) if p99 > 0 else 1.0,
    )


def selection_score(
    chi_holdout: float | None, chi_fit: float | None, structure: float, n_params: int
) -> float:
    """``|ln χ| + 0.5·structure + 0.02·n_params`` (χ on the hold-out, else on the fit)."""
    chi = chi_holdout if chi_holdout is not None else chi_fit
    if chi is None or not math.isfinite(chi) or chi <= 0:
        return math.inf
    return (
        abs(math.log(chi))
        + SCORE_WEIGHTS["structure"] * float(structure)
        + SCORE_WEIGHTS["n_params"] * int(n_params)
    )


def is_accepted(chi_holdout: float | None, chi_fit: float | None, structure: float) -> bool:
    """``0.8 <= χ <= 1.25`` (hold-out, else fit) and ``structure < 0.15``."""
    chi = chi_holdout if chi_holdout is not None else chi_fit
    if chi is None or not math.isfinite(chi):
        return False
    return ACCEPT_CHI[0] <= chi <= ACCEPT_CHI[1] and float(structure) < ACCEPT_STRUCTURE


def chi_band(chi: float, estimated: bool) -> str:
    """The noise-floor band of :func:`nefi.quick_report` for ``χ`` (label only)."""
    from ..auto import _fit_verdict

    return _fit_verdict(float(chi), bool(estimated)).split(" —")[0].strip()


# =============================================================================================
# the packet
# =============================================================================================
@dataclass
class EvidencePacket:
    """Everything one experiment says about one model (see the module docstring).

    ``to_dict`` / ``from_dict`` round-trip through JSON (non-finite numbers become ``None``);
    :meth:`agent_view` is the compact part shown to the agent. ``params_at_bound`` names the
    estimates within 5 % of a bracket edge (in the parameter's own coordinate: log space for
    ``log: true``); ``param_sensitivity`` is the relative change of the misfit for ±10 % of each
    estimate with the field fixed, which is not meaningful for parameters near zero.

    ``noise_params`` holds the parameters of a signal-dependent noise model (``noise_model``
    ``"affine"`` / ``"poisson_gaussian"``), whose per-entry σ of the prediction the χ values use;
    ``sigma_data`` is the noise level of the data themselves (known, or estimated from all
    observed entries: the same for every model). With a hold-out of whole slices
    (``holdout_kind = "slices"``) ``slice_axis`` names the axis and ``chi_slices`` lists, for
    every slice along it, ``{"index", "held_out", "n", "chi", "rmse"}``.

    On a task whose noise is not known, every χ, the residual statistics, the score and the
    acceptance use the shared noise map of the data (:mod:`nefi.scientist.noise`); when the
    model's own ``NOISE`` differs from it, ``own_noise`` names it and ``sigma_own_noise``,
    ``chi_fit_own_noise`` and ``chi_holdout_own_noise`` are the χ values under it (what the
    model was fitted with; never used for acceptance). ``data_stats`` lists the statistics of
    the recording the model read (``data_stat``: ``{stat, per, axis, edges, index, call}``;
    each counts in ``n_params``) and ``data_stat_holdout_fraction`` the share of the held-out
    entries inside their regions.
    """

    model_id: str
    ok: bool
    error: str | None = None
    sigma: float | None = None
    sigma_source: str = ""
    rmse_fit: float | None = None
    chi_fit: float | None = None
    rmse_holdout: float | None = None
    chi_holdout: float | None = None
    residual: ResidualStats | None = None
    params: dict[str, float] = dc_field(default_factory=dict)
    param_sensitivity: dict[str, float] = dc_field(default_factory=dict)
    field: FieldStats | None = None
    run: RunStats | None = None
    n_params: int = 0
    score: float = math.inf
    verdict: str = ""
    figures: dict[str, str] = dc_field(default_factory=dict)
    noise_model: str = "auto"
    n_fit: int = 0
    n_holdout: int = 0
    params_at_bound: dict[str, str] = dc_field(default_factory=dict)
    accepted: bool = False
    recon: str | None = None
    noise_params: dict[str, float] = dc_field(default_factory=dict)
    sigma_data: float | None = None
    holdout_kind: str = ""
    slice_axis: int | None = None
    chi_slices: list[dict[str, Any]] = dc_field(default_factory=list)
    own_noise: str | None = None
    sigma_own_noise: float | None = None
    chi_fit_own_noise: float | None = None
    chi_holdout_own_noise: float | None = None
    data_stats: list[dict[str, Any]] = dc_field(default_factory=list)
    data_stat_holdout_fraction: float | None = None

    @property
    def structure(self) -> float:
        return self.residual.structure_score if self.residual is not None else 0.0

    @property
    def chi(self) -> float | None:
        """χ used for selection: on the hold-out when there is one, else on the fit."""
        return self.chi_holdout if self.chi_holdout is not None else self.chi_fit

    @staticmethod
    def failure(model_id: str, error: str) -> EvidencePacket:
        """Packet of an experiment that did not produce a fit."""
        first = (error or "unknown error").strip().splitlines()
        return EvidencePacket(
            model_id=model_id,
            ok=False,
            error=error,
            verdict="failed: " + (first[-1] if first else "unknown error")[:300],
        )

    def misfit_verdict(self) -> str:
        """Verdict from the fitted entries only (the ``misfit_only`` evidence mode)."""
        if not self.ok or self.chi_fit is None:
            return self.verdict
        est = self.sigma_source.startswith("estimated")
        return f"χ_fit {self.chi_fit:.2f} ({chi_band(self.chi_fit, est)})"

    def summary_row(self, mode: str = "full") -> dict[str, Any]:
        """One row of a model comparison."""
        row: dict[str, Any] = {"model_id": self.model_id, "ok": self.ok}
        if not self.ok:
            row["error"] = (self.verdict or "failed")[:200]
            return row
        row.update(chi_fit=_round(self.chi_fit), n_params=self.n_params)
        if mode == "full":
            row.update(
                chi_holdout=_round(self.chi_holdout),
                structure=_round(self.structure),
                score=_round(self.score),
                accepted=self.accepted,
            )
        row["params"] = _round(dict(self.params))
        return row

    def slice_view(self) -> dict[str, Any] | None:
        """Per-slice χ for the agent: every held-out slice, and every fitted slice (or, with
        more than :data:`MAX_SLICES_LISTED` of them, their range and the three worst);
        ``None`` without a slice hold-out."""
        if self.slice_axis is None or not self.chi_slices:
            return None
        held = {str(s["index"]): _round(s["chi"]) for s in self.chi_slices if s.get("held_out")}
        fitted = [s for s in self.chi_slices if not s.get("held_out") and s.get("chi") is not None]
        out: dict[str, Any] = {"axis": self.slice_axis, "held_out": held}
        if len(fitted) <= MAX_SLICES_LISTED:
            out["fitted"] = {str(s["index"]): _round(s["chi"]) for s in fitted}
        elif fitted:
            chis = np.array([float(s["chi"]) for s in fitted])
            worst = sorted(fitted, key=lambda s: -float(s["chi"]))[:3]
            out["fitted"] = {
                "n": len(fitted),
                "min": _round(float(chis.min())),
                "median": _round(float(np.median(chis))),
                "max": _round(float(chis.max())),
                "worst": {str(s["index"]): _round(s["chi"]) for s in worst},
            }
        return out

    def agent_view(self, mode: str = "full") -> dict[str, Any]:
        """The packet as the agent sees it.

        ``mode="misfit_only"`` keeps the fit on the fitted entries, the parameters, the field
        and the run, and hides the hold-out (and the per-slice χ), the residual structure, the
        score and the acceptance (they are still computed and stored in the session's records).
        """
        v: dict[str, Any] = {"model_id": self.model_id, "ok": self.ok}
        if not self.ok:
            v.update(error=self.error, verdict=self.verdict)
            return v
        full = mode == "full"
        v["verdict"] = self.verdict if full else self.misfit_verdict()
        v.update(
            noise_model=self.noise_model,
            sigma=_round(self.sigma),
            sigma_source=self.sigma_source,
        )
        if self.noise_params:
            v["noise_params"] = _round(dict(self.noise_params))
        if self.sigma_data is not None:
            v["sigma_data"] = _round(self.sigma_data)
        v.update(n_fit=self.n_fit, rmse_fit=_round(self.rmse_fit), chi_fit=_round(self.chi_fit))
        if self.own_noise is not None:
            v.update(own_noise=self.own_noise, chi_fit_own_noise=_round(self.chi_fit_own_noise))
        if full:
            v.update(
                n_holdout=self.n_holdout,
                rmse_holdout=_round(self.rmse_holdout),
                chi_holdout=_round(self.chi_holdout),
            )
            if self.own_noise is not None:
                v["chi_holdout_own_noise"] = _round(self.chi_holdout_own_noise)
            slices = self.slice_view()
            if slices is not None:
                v["chi_by_slice"] = slices
            v.update(
                score=_round(self.score),
                accepted=self.accepted,
                residual=_round(asdict(self.residual)) if self.residual else None,
            )
        v.update(
            params=_round(dict(self.params)),
            params_at_bound=dict(self.params_at_bound),
            param_sensitivity=_round(dict(self.param_sensitivity)),
            n_params=self.n_params,
            field=_round(asdict(self.field)) if self.field else None,
        )
        if self.data_stats:
            v["data_stats"] = [str(s.get("call")) for s in self.data_stats]
            if full and self.data_stat_holdout_fraction is not None:
                v["data_stat_holdout_fraction"] = _round(self.data_stat_holdout_fraction)
        if self.run is not None:
            curve = self.run.loss_curve
            idx = sorted(set(np.linspace(0, len(curve) - 1, min(len(curve), 8)).astype(int)))
            v["run"] = {
                "steps": self.run.steps,
                "seconds": _round(self.run.seconds, 3),
                "stop": list(self.run.stop),
                "device": self.run.device,
                "data_loss_curve": [_round(curve[i]) for i in idx] if curve else [],
                "decisions": {
                    k: self.run.decisions[k] for k in SHOWN_DECISIONS if k in self.run.decisions
                },
            }
        return v

    # ---- serialization ----------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        def clean(v: Any) -> Any:
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            if isinstance(v, list | tuple):
                return [clean(x) for x in v]
            if isinstance(v, float):
                return v if math.isfinite(v) else None
            if isinstance(v, np.generic):
                return clean(v.item())
            return v

        return clean(asdict(self))

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> EvidencePacket:
        d = dict(d)
        known = {f.name for f in fields(EvidencePacket)}
        d = {k: v for k, v in d.items() if k in known}

        def build(cls: type, value: Any) -> Any:
            if value is None:
                return None
            names = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in dict(value).items() if k in names})

        d["residual"] = build(ResidualStats, d.get("residual"))
        d["field"] = build(FieldStats, d.get("field"))
        d["run"] = build(RunStats, d.get("run"))
        d["score"] = math.inf if d.get("score") is None else float(d["score"])
        return EvidencePacket(**d)

    def to_json(self, indent: int | None = 1) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())
        return path

    @staticmethod
    def load(path: str | Path) -> EvidencePacket:
        return EvidencePacket.from_dict(json.loads(Path(path).read_text()))


def make_verdict(p: EvidencePacket) -> str:
    """One line: noise-floor band of χ, over-fitting, residual structure, bounds, acceptance."""
    if not p.ok:
        return p.verdict or "failed"
    chi = p.chi
    if chi is None:
        return "no comparable data (the prediction does not match the data)"
    which = "holdout" if p.chi_holdout is not None else "fit"
    parts = [f"χ_{which} {chi:.2f} ({chi_band(chi, p.sigma_source.startswith('estimated'))})"]
    held = [s for s in p.chi_slices if s.get("held_out") and s.get("chi") is not None]
    if p.chi_holdout is not None and held:
        worst = max(held, key=lambda s: float(s["chi"]))
        parts.append(
            f"{len(held)} held-out slices along axis {p.slice_axis} (worst: slice "
            f"{worst['index']}, χ {float(worst['chi']):.2f})"
        )
    if (
        p.chi_holdout is not None
        and p.chi_fit is not None
        and p.chi_holdout > ACCEPT_CHI[1]
        and p.chi_holdout > 1.3 * p.chi_fit
    ):
        parts.append(
            f"held-out entries fit worse than the fitted ones (χ_fit {p.chi_fit:.2f}): "
            "over-fitting, or a flexible field standing in for missing physics"
        )
    s = p.structure
    parts.append(f"residual {'structured' if s >= ACCEPT_STRUCTURE else 'white'} ({s:.2f})")
    if p.params_at_bound:
        parts.append("at a bound: " + ", ".join(f"{k} ({b})" for k, b in p.params_at_bound.items()))
    parts.append("accepted" if p.accepted else "not accepted")
    return "; ".join(parts)


# =============================================================================================
# the best model
# =============================================================================================
def misfit_rank(p: EvidencePacket) -> float:
    """``|ln χ_fit| + 0.02 · n_params``: the ranking of the ``misfit_only`` evidence mode, built
    from fields the agent sees (``inf`` for a failed run).

    Example::

        misfit_rank(packet)        # 0.04 for χ_fit = 1.0 with two parameters
    """
    chi = p.chi_fit
    if not p.ok or chi is None or not math.isfinite(chi) or chi <= 0:
        return math.inf
    return abs(math.log(chi)) + SCORE_WEIGHTS["n_params"] * int(p.n_params)


def rank_packets(packets: Sequence[EvidencePacket], mode: str = "full") -> list[EvidencePacket]:
    """Experiments best first.

    ``mode="full"``: accepted models first, each group by score (ties: fewer parameters, earlier
    run); failed runs last. ``mode="misfit_only"``: by :func:`misfit_rank` (χ_fit closest to 1).
    """
    misfit = mode == "misfit_only"

    def key(item: tuple[int, EvidencePacket]) -> tuple[float, ...]:
        i, p = item
        if misfit:
            return (misfit_rank(p), p.n_params, i)
        if not p.ok or not math.isfinite(p.score):
            return (2, math.inf, p.n_params, i)
        return (0 if p.accepted else 1, p.score, p.n_params, i)

    return [p for _, p in sorted(enumerate(packets), key=key)]


def best_packet(
    packets: Sequence[EvidencePacket], mode: str = "full"
) -> tuple[EvidencePacket | None, str]:
    """The best experiment and the rule that chose it (:data:`BEST_RULES`).

    ``mode="full"``: the accepted model with the lowest score, else the lowest score.
    ``mode="misfit_only"``: the successful model whose χ_fit is closest to 1 (no withheld field
    enters). ``(None, "no successful experiment yet")`` when no experiment produced a fit.

    Example::

        best, rule = best_packet(session.packets())     # rule: "lowest score among the ..."
    """
    ranked = rank_packets(packets, mode)
    best = ranked[0] if ranked else None
    if mode == "misfit_only":
        if best is None or not math.isfinite(misfit_rank(best)):
            return None, BEST_RULES["none"]
        return best, BEST_RULES["misfit_only"]
    if best is None or not best.ok or not math.isfinite(best.score):
        return None, BEST_RULES["none"]
    return best, BEST_RULES["accepted" if best.accepted else "score"]


def compute_evidence(
    *,
    model_id: str,
    y: Any,
    pred: Any,
    observed: Any,
    holdout: Any,
    sigma: float,
    sigma_source: str,
    noise_model: str | float = "auto",
    params: Mapping[str, float] | None = None,
    param_sensitivity: Mapping[str, float] | None = None,
    params_at_bound: Mapping[str, str] | None = None,
    field: FieldStats | None = None,
    run: RunStats | None = None,
    n_params: int = 0,
    figures: Mapping[str, str] | None = None,
    recon: str | None = None,
    noise_params: Mapping[str, float] | None = None,
    sigma_data: float | None = None,
    holdout_kind: str = "",
    slice_axis: int | None = None,
    shared_sigma: Any = None,
    shared_source: str | None = None,
    report_own: bool = False,
    data_stats: Sequence[Mapping[str, Any]] | None = None,
    data_stat_holdout_fraction: float | None = None,
) -> EvidencePacket:
    """Build the packet of one experiment from data, prediction and masks.

    With ``shared_sigma`` (the per-entry noise map of a task whose noise is not known, the same
    for every model: :func:`nefi.scientist.runner.data_noise`) every χ, the per-slice χ, the
    residual statistics, the score and the acceptance use that map, and the packet's ``sigma``
    is its RMS over the fitted entries (``sigma_source``: ``shared_source``). ``report_own``
    then adds the χ values under the model's own noise (``noise_model``, ``noise_params``,
    ``sigma``) as ``chi_fit_own_noise`` / ``chi_holdout_own_noise``.

    Args:
        model_id: model id.
        y, pred: measurement and prediction (same shape; complex data as stacked real/imag).
        observed, holdout: boolean masks (held-out entries are observed and never fitted).
        sigma: noise standard deviation (known, or estimated from the data).
        sigma_source: ``"known"`` or ``"estimated (<method>)"``.
        noise_model: the model's ``NOISE``; ``"poisson"`` uses ``sqrt(prediction)`` per entry,
            ``"affine"`` / ``"poisson_gaussian"`` the per-entry σ of the prediction under
            ``noise_params`` (:func:`noise_sigma`).
        noise_params: ``{"a", "b"}`` / ``{"gain", "read"}`` of a signal-dependent model.
        sigma_data: the data's own noise level (default ``sigma``), reported for comparison.
        holdout_kind: ``"random"`` / ``"slices"`` (recorded).
        slice_axis: axis of a whole-slice hold-out: adds χ per slice (``chi_slices``).
        shared_sigma: the shared noise map (data-shaped; ``None``: the model's noise decides).
        shared_source: ``sigma_source`` of the shared map.
        report_own: with ``shared_sigma``, also report χ under the model's own noise.
        data_stats, data_stat_holdout_fraction: the statistics of the recording the model read
            and the share of the held-out entries inside their regions (recorded).
        params, param_sensitivity, params_at_bound, field, run, n_params, figures, recon: the
            remaining packet fields.

    Example::

        y = np.random.default_rng(0).normal(size=(16, 16))
        p = compute_evidence(model_id="v1", y=y, pred=np.zeros_like(y), observed=None,
                             holdout=np.zeros(y.shape, bool), sigma=1.0, sigma_source="known")
        assert p.accepted
    """
    y_ = _np64(y)
    pr = _np64(pred)
    signal_noise = str(noise_model) in ("affine", "poisson_gaussian")
    if signal_noise and not noise_params:
        raise ValueError(f"noise model {noise_model!r} needs its noise_params")
    base = dict(
        params=dict(params or {}),
        param_sensitivity=dict(param_sensitivity or {}),
        params_at_bound=dict(params_at_bound or {}),
        field=field,
        run=run,
        n_params=int(n_params),
        figures=dict(figures or {}),
        noise_model=str(noise_model),
        recon=recon,
        noise_params={k: float(v) for k, v in (noise_params or {}).items() if k != "kind"},
        sigma_data=_f(sigma if sigma_data is None else sigma_data),
        holdout_kind=str(holdout_kind or ""),
        slice_axis=None if slice_axis is None else int(slice_axis) % max(1, y_.ndim),
        data_stats=[dict(s) for s in (data_stats or [])],
        data_stat_holdout_fraction=_f(data_stat_holdout_fraction),
    )
    if pr.shape != y_.shape:
        p = EvidencePacket.failure(
            model_id, f"the prediction has shape {pr.shape} but the data have shape {y_.shape}"
        )
        for k, v in base.items():
            setattr(p, k, v)
        return p
    obs = _mask(observed, y_.shape)
    hold = _mask(holdout, y_.shape) & obs if holdout is not None else np.zeros(y_.shape, bool)
    fit = obs & ~hold
    if not np.isfinite(pr[obs]).all():
        p = EvidencePacket.failure(model_id, "the prediction contains NaN or inf values")
        for k, v in base.items():
            setattr(p, k, v)
        return p
    r = y_ - pr
    s_map, sigma_rep, source = sigma_map(
        noise_model, pr, sigma, fit, noise_params=base["noise_params"]
    )
    sigma_source = source or sigma_source

    def misfit(mask: np.ndarray, s: np.ndarray) -> tuple[float | None, float | None]:
        if not mask.any():
            return None, None
        rm = r[mask]
        return float(np.sqrt(np.mean(rm**2))), float(np.sqrt(np.mean((rm / s[mask]) ** 2)))

    if shared_sigma is not None:
        shared = np.broadcast_to(_np64(shared_sigma), y_.shape)
        if report_own:  # the χ under the model's own noise, before the shared map replaces it
            base["own_noise"] = sigma_source if source else noise_label_text(noise_model, sigma)
            base["sigma_own_noise"] = _f(sigma_rep)
            base["chi_fit_own_noise"] = misfit(fit, s_map)[1]
            base["chi_holdout_own_noise"] = misfit(hold, s_map)[1]
        s_map = shared
        sel = fit if fit.any() else obs
        sigma_rep = float(np.sqrt(np.mean(shared[sel] ** 2))) if sel.any() else math.nan
        sigma_source = shared_source or sigma_source
    rmse_fit, chi_fit = misfit(fit, s_map)
    rmse_hold, chi_hold = misfit(hold, s_map)
    res = residual_stats(r, fit, sigma=s_map, prediction=pr)
    if base["slice_axis"] is not None:
        base["chi_slices"] = slice_chi(r, s_map, obs, hold, base["slice_axis"])
    p = EvidencePacket(
        model_id=model_id,
        ok=True,
        sigma=sigma_rep,
        sigma_source=sigma_source,
        rmse_fit=rmse_fit,
        chi_fit=chi_fit,
        rmse_holdout=rmse_hold,
        chi_holdout=chi_hold,
        residual=res,
        n_fit=int(fit.sum()),
        n_holdout=int(hold.sum()),
        **base,  # type: ignore[arg-type]
    )
    p.score = selection_score(chi_hold, chi_fit, res.structure_score, p.n_params)
    p.accepted = is_accepted(chi_hold, chi_fit, res.structure_score)
    p.verdict = make_verdict(p)
    return p


# =============================================================================================
# data inspection
# =============================================================================================
def _noise_by_level(y: np.ndarray, obs: np.ndarray, n_bins: int = 4) -> list[dict[str, float]]:
    """Noise σ (robust stencil estimate) in bins of the local signal level."""
    axes = [a for a in range(y.ndim) if y.shape[a] >= 8]
    if not axes:
        return []
    if len(axes) >= 2:
        a0, a1 = axes[-2], axes[-1]
        k1 = np.array([1.0, -2.0, 1.0])
        res = np.zeros_like(y)
        loc = np.zeros_like(y)
        ok = np.ones_like(obs)
        for i, wi in enumerate(k1):
            for j, wj in enumerate(k1):
                sh_y = np.roll(np.roll(y, 1 - i, axis=a0), 1 - j, axis=a1)
                sh_m = np.roll(np.roll(obs, 1 - i, axis=a0), 1 - j, axis=a1)
                res += wi * wj * sh_y
                loc += sh_y / 9.0
                ok &= sh_m
        norm = 6.0
        valid = ok.copy()
        for a in (a0, a1):
            edge = [slice(None)] * y.ndim
            edge[a] = slice(0, 1)
            valid[tuple(edge)] = False
            edge[a] = slice(-1, None)
            valid[tuple(edge)] = False
    else:
        a = axes[0]
        k = np.array([1.0, -4.0, 6.0, -4.0, 1.0])
        res = np.zeros_like(y)
        loc = np.zeros_like(y)
        valid = obs.copy()
        for i, w in enumerate(k):
            sh_y = np.roll(y, 2 - i, axis=a)
            res += w * sh_y
            loc += sh_y / 5.0
            valid &= np.roll(obs, 2 - i, axis=a)
        for s in (slice(0, 2), slice(-2, None)):
            edge = [slice(None)] * y.ndim
            edge[a] = s
            valid[tuple(edge)] = False
        norm = math.sqrt(70.0)
    rv, lv = res[valid], loc[valid]
    min_per_bin = 64  # the MAD estimate of one bin is then good to about ±15 %
    if rv.size < n_bins * min_per_bin:
        return []
    qs = np.quantile(lv, np.linspace(0, 1, n_bins + 1))
    out = []
    for i in range(n_bins):
        sel = (lv >= qs[i]) & ((lv <= qs[i + 1]) if i == n_bins - 1 else (lv < qs[i + 1]))
        if sel.sum() < min_per_bin:
            continue
        rr = rv[sel]
        sig = 1.482602218505602 * float(np.median(np.abs(rr - np.median(rr)))) / norm
        out.append({"level": float(np.median(lv[sel])), "sigma": sig, "n": int(sel.sum())})
    return out


def frame_stats(a: Any, observed: Any = None, max_frames: int = MAX_FRAMES) -> dict[str, Any]:
    """Statistics of every slice along the leading axis (observed entries only).

    Returns:
        ``{"axis": 0, "n": n, "mean": [...], "std": [...], "min": [...], "max": [...]}`` for the
        first ``max_frames`` slices (``"shown"`` says how many when there are more); slices
        without observed entries get ``None``.

    Example::

        frame_stats(np.stack([np.zeros((8, 8)), np.ones((8, 8))]))["mean"]     # [0.0, 1.0]
    """
    v = _np64(a)
    m = _mask(observed, v.shape)
    n = int(v.shape[0]) if v.ndim else 0
    out: dict[str, Any] = {"axis": 0, "n": n, "mean": [], "std": [], "min": [], "max": []}
    for k in range(min(n, int(max_frames))):
        vk = v[k][m[k]]
        for key, fn in (("mean", np.mean), ("std", np.std), ("min", np.min), ("max", np.max)):
            out[key].append(_round(_f(fn(vk))) if vk.size else None)
    if n > max_frames:
        out["shown"] = int(max_frames)
    return out


def data_summary(y: Any, observed: Any = None, *, noise_std: float | None = None) -> dict[str, Any]:
    """Statistics of a measurement for ``inspect_data`` (values, noise, spectrum, smoothness).

    Data with more than two axes also get ``frames``: the mean, std, min and max of every slice
    along the leading axis (:func:`frame_stats`).

    Example::

        s = data_summary(np.random.default_rng(0).normal(size=(32, 32)))
        s["noise"]["estimated_sigma"]        # ≈ 1
    """
    import torch

    from ..auto import estimate_noise
    from ..measurement import Measurement

    complex_data = bool(torch.is_tensor(y) and y.is_complex()) or np.iscomplexobj(y)
    a = _np64(torch.as_tensor(np.asarray(y)) if not torch.is_tensor(y) and complex_data else y)
    if complex_data and observed is not None:  # stacked real/imag: one mask entry per part
        m = _np64(observed) > 0.5
        observed = np.broadcast_to(m, a.shape[:-1])[..., None].repeat(2, axis=-1)
    y_t = torch.as_tensor(np.asarray(a, dtype=np.float32))
    obs = _mask(observed, tuple(y_t.shape))
    meas = Measurement(y_t.clone(), mask=torch.as_tensor(obs.astype(np.float32)))
    try:
        sigma = float(estimate_noise(meas, store=True))
        method = meas.meta.get("noise_estimator", "auto")
    except Exception:  # noqa: BLE001 - tiny or degenerate data
        sigma, method = None, None
    v = a[obs]
    pct = np.percentile(v, [1, 5, 50, 95, 99]) if v.size else np.zeros(5)
    integer = bool(v.size and np.all(np.abs(v - np.round(v)) < 1e-6))
    stats = residual_stats(a - (v.mean() if v.size else 0.0), obs)
    ref = noise_std if noise_std is not None else sigma
    frames = None
    if a.ndim - (1 if complex_data else 0) > 2:  # several frames (stacked real/imag for complex)
        frames = frame_stats(a, obs)
    out = {
        "values": {
            "min": _f(v.min()) if v.size else None,
            "max": _f(v.max()) if v.size else None,
            "mean": _f(v.mean()) if v.size else None,
            "std": _f(v.std()) if v.size else None,
            "p01": _f(pct[0]),
            "p05": _f(pct[1]),
            "p50": _f(pct[2]),
            "p95": _f(pct[3]),
            "p99": _f(pct[4]),
            "frac_negative": _f(np.mean(v < 0)) if v.size else None,
            "frac_zero": _f(np.mean(v == 0)) if v.size else None,
            "integer_valued": integer,
        },
        "noise": {
            "known_sigma": noise_std,
            "estimated_sigma": _f(sigma),
            "estimator": method,
            "snr": _f(v.std() / ref) if (ref and v.size) else None,
            "by_level": _noise_by_level(a, obs),
        },
        "structure": {
            "lag1_autocorr": stats.lag1_autocorr,
            "low_freq_fraction": stats.low_freq_fraction,
        },
    }
    if frames is not None:
        out["frames"] = frames
    return out


# =============================================================================================
# figures
# =============================================================================================
def _figure(width_px: int = FIGURE_WIDTH_PX, height_px: int = 260):
    from matplotlib.figure import Figure

    dpi = 96
    return Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, layout="constrained")


def _display(a: np.ndarray) -> tuple[np.ndarray, str]:
    """A 1-D or 2-D view of ``a`` (middle slices of leading axes) and a note."""
    note = ""
    while a.ndim > 2:
        k = a.shape[0] // 2
        note += f"[{k}]"
        a = a[k]
    return a, (f" slice {note}" if note else "")


def _slice_indices(shape: Sequence[int]) -> list[tuple[int, ...]]:
    """Index tuples of the slices a figure shows: ``[()]`` (everything) up to two axes, else the
    first, middle and last index of the leading axis (each followed by the middle index of any
    further leading axes)."""
    if len(shape) <= 2:
        return [()]
    rest = tuple(int(s) // 2 for s in shape[1:-2])
    return [(k, *rest) for k in sorted({0, int(shape[0]) // 2, int(shape[0]) - 1})]


def _label(idx: tuple[int, ...]) -> str:
    return (" " + "".join(f"[{i}]" for i in idx)) if idx else ""


def _show(ax: Any, a: np.ndarray, title: str, **kw: Any) -> None:
    a, note = _display(np.asarray(a, dtype=float))
    if a.ndim == 0:
        a = a.reshape(1)
    if a.ndim == 1:
        ax.plot(a, lw=1.0, color=kw.get("color", "C0"))
        ax.set_xlim(0, max(1, a.size - 1))
    else:
        im = ax.imshow(a, cmap=kw.get("cmap", "gray"), vmin=kw.get("vmin"), vmax=kw.get("vmax"))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.figure.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    ax.set_title(title + note, fontsize=8)
    ax.tick_params(labelsize=6)


def plot_panel(
    path: str | Path,
    y: np.ndarray,
    pred: np.ndarray,
    z: np.ndarray | None,
    field: np.ndarray,
    *,
    title: str = "",
) -> Path:
    """``data | prediction | residual (σ) | reconstruction`` (residual omitted when ``z`` is
    None).

    Data with more than two axes get one row per shown slice — the first, middle and last along
    the leading axis, named in the panel titles (``data [0]``, …) — and the reconstruction is
    drawn once, in the first row.
    """
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    rows = _slice_indices(y.shape)
    panels = 4 if z is not None else 3
    fig = _figure(FIGURE_WIDTH_PX, 230 if len(rows) == 1 else 40 + 190 * len(rows))
    axs = fig.subplots(len(rows), panels, squeeze=False)
    lo, hi = np.nanpercentile(y, [0.5, 99.5]) if np.isfinite(y).any() else (0, 1)
    zz = None if z is None else np.clip(np.asarray(z, dtype=float), -4, 4)
    for r, idx in enumerate(rows):
        lab = _label(idx)
        _show(axs[r, 0], y[idx], "data" + lab, vmin=lo, vmax=hi)
        _show(axs[r, 1], pred[idx], "prediction" + lab, vmin=lo, vmax=hi)
        if zz is not None:
            _show(
                axs[r, 2], zz[idx], "residual / σ" + lab, cmap="RdBu_r", vmin=-4, vmax=4, color="C3"
            )
        if r == 0:
            _show(axs[r, -1], field, "reconstruction", cmap="viridis", color="C2")
        else:
            axs[r, -1].set_axis_off()
    if title:
        fig.suptitle(title, fontsize=9)
    path = Path(path)
    fig.savefig(path)
    return path


def radial_spectrum(
    z: np.ndarray, mask: np.ndarray | None = None, *, min_axis: int = MIN_AXIS, n_bins: int = 24
) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged power of ``z`` (zero outside ``mask``), 1 for white unit noise.

    Returns:
        ``(rho, power)`` with ``rho = |f| / f_Nyquist`` at the bin centres.
    """
    z = _np64(z)
    m = _mask(mask, z.shape)
    zc = np.where(m, z - (z[m].mean() if m.any() else 0.0), 0.0)
    axes = [a for a in range(z.ndim) if z.shape[a] >= min_axis]
    if not axes:
        return np.zeros(0), np.zeros(0)
    p = _spectrum(zc, axes)
    n_slices = int(np.prod([z.shape[a] for a in range(z.ndim) if a not in axes]) or 1)
    p = p / max(1.0, m.sum() / n_slices)
    rho = _freq_grid([z.shape[a] for a in axes])
    edges = np.linspace(0, rho.max() + 1e-9, n_bins + 1)
    idx = np.digitize(rho.ravel(), edges) - 1
    flat = p.ravel()
    centers, power = [], []
    for b in range(n_bins):
        sel = (idx == b) & (rho.ravel() > 0)
        if sel.any():
            centers.append(0.5 * (edges[b] + edges[b + 1]))
            power.append(float(flat[sel].mean()))
    return np.asarray(centers), np.asarray(power)


def plot_residual_spectrum(path: str | Path, z: np.ndarray, mask: np.ndarray | None) -> Path:
    """Radial power spectrum of the residual in σ units (flat at 1 for white noise)."""
    rho, power = radial_spectrum(z, mask)
    fig = _figure(512, 300)
    ax = fig.subplots()
    if rho.size:
        ax.semilogy(rho, np.maximum(power, 1e-6), "o-", ms=3, lw=1)
    ax.axhline(1.0, color="k", lw=0.8, ls="--", label="white noise")
    ax.axvline(LOW_FREQ, color="C3", lw=0.8, ls=":", label="¼ Nyquist")
    ax.set_xlabel("|f| / f_Nyquist", fontsize=8)
    ax.set_ylabel("residual power (σ² units)", fontsize=8)
    ax.set_title("residual spectrum", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    path = Path(path)
    fig.savefig(path)
    return path


def _log_axis_curve(
    loss: Sequence[float], noise_floor: float | None, label: str
) -> tuple[np.ndarray, str, float | None]:
    """A loss curve ready for a logarithmic axis: ``(curve, axis label, floor line)``.

    A curve that reaches zero or below (the Poisson negative log-likelihood) becomes
    ``loss − min(loss) + offset`` — the noise floor when one is given, else 0.1 % of the range —
    with a label that says so and no floor line (the shifted minimum sits at the offset).
    """
    curve = np.asarray(list(loss), dtype=float)
    finite = curve[np.isfinite(curve)]
    if not finite.size or float(finite.min()) > 0.0:
        return curve, label, noise_floor
    lo, span = float(finite.min()), float(finite.max() - finite.min())
    offset = float(noise_floor) if noise_floor else max(1e-3 * span, 1e-12)
    text = "noise floor" if noise_floor else f"{offset:.2g}"
    return curve - lo + offset, f"{label} − its minimum + {text}", None


def plot_fit_curve(
    path: str | Path,
    steps: Sequence[float],
    loss: Sequence[float],
    noise_floor: float | None,
    y: np.ndarray,
    pred: np.ndarray,
    fit: np.ndarray,
    holdout: np.ndarray,
    max_points: int = 4000,
    *,
    loss_label: str = "data loss",
    floor_label: str = "σ² (noise floor)",
) -> Path:
    """Data loss against optimization step, and data against prediction (fit / hold-out).

    The loss axis is logarithmic. A curve that reaches zero or below (a likelihood such as the
    Poisson negative log-likelihood) is drawn as ``loss − min(loss) + floor`` — ``floor`` is the
    noise floor when one is given, else 0.1 % of the curve's range — and its axis label says so.
    """
    fig = _figure(FIGURE_WIDTH_PX, 280)
    ax1, ax2 = fig.subplots(1, 2)
    curve, label, floor = _log_axis_curve(loss, noise_floor, loss_label)
    if curve.size:
        ax1.semilogy(list(steps), np.maximum(curve, 1e-30), lw=1)
    if floor:
        ax1.axhline(floor, color="k", lw=0.8, ls="--", label=floor_label)
        ax1.legend(fontsize=7)
    ax1.set_xlabel("step", fontsize=8)
    ax1.set_ylabel(label, fontsize=7 if len(label) > 30 else 8)
    ax1.set_title("fit curve", fontsize=9)
    rng = np.random.default_rng(0)
    for mask, name, kw in ((fit, "fit", {"s": 2, "alpha": 0.4}), (holdout, "hold-out", {"s": 4})):
        idx = np.flatnonzero(mask.ravel())
        if idx.size > max_points:
            idx = rng.choice(idx, max_points, replace=False)
        if idx.size:
            ax2.scatter(pred.ravel()[idx], y.ravel()[idx], label=name, **kw)
    lo = float(np.nanmin([np.nanmin(y), np.nanmin(pred)]))
    hi = float(np.nanmax([np.nanmax(y), np.nanmax(pred)]))
    ax2.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax2.set_xlabel("prediction", fontsize=8)
    ax2.set_ylabel("data", fontsize=8)
    ax2.set_title("data vs prediction", fontsize=9)
    ax2.legend(fontsize=7, markerscale=3)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7)
    path = Path(path)
    fig.savefig(path)
    return path


def plot_data(fig_dir: str | Path, y: np.ndarray, observed: np.ndarray | None) -> dict[str, str]:
    """Thumbnails of a measurement: ``data_image.png``, ``data_histogram.png``,
    ``data_spectrum.png`` in ``fig_dir``.

    Data with more than two axes are shown as their first, middle and last slice along the
    leading axis (named in the titles).

    Returns:
        ``{name: path}``.
    """
    d = Path(fig_dir)
    d.mkdir(parents=True, exist_ok=True)
    a = _np64(y)
    obs = _mask(observed, a.shape)
    shown = np.where(obs, a, np.nan)
    out: dict[str, str] = {}
    slices = _slice_indices(a.shape)
    fig = _figure(420 if len(slices) == 1 else FIGURE_WIDTH_PX, 340 if len(slices) == 1 else 300)
    axs = fig.subplots(1, len(slices), squeeze=False)[0]
    finite = shown[np.isfinite(shown)]
    lo, hi = np.percentile(finite, [0.5, 99.5]) if finite.size else (0.0, 1.0)
    for ax, idx in zip(axs, slices):
        _show(ax, shown[idx], "measurement" + _label(idx), vmin=lo, vmax=hi)
    if not obs.all():
        fig.suptitle("white: unobserved entries", fontsize=8)
    p = d / "data_image.png"
    fig.savefig(p)
    out["data_image"] = str(p)
    fig = _figure(420, 300)
    ax = fig.subplots()
    ax.hist(a[obs].ravel(), bins=60, log=True)
    ax.set_title("histogram of the observed values", fontsize=9)
    ax.tick_params(labelsize=7)
    p = d / "data_histogram.png"
    fig.savefig(p)
    out["data_histogram"] = str(p)
    rho, power = radial_spectrum(a, obs)
    fig = _figure(420, 300)
    ax = fig.subplots()
    if rho.size:
        ax.loglog(np.maximum(rho, 1e-3), np.maximum(power, 1e-12), "o-", ms=3, lw=1)
    ax.set_xlabel("|f| / f_Nyquist", fontsize=8)
    ax.set_ylabel("power", fontsize=8)
    ax.set_title("radial power spectrum of the data", fontsize=9)
    ax.tick_params(labelsize=7)
    p = d / "data_spectrum.png"
    fig.savefig(p)
    out["data_spectrum"] = str(p)
    return out


__all__ = [
    "ACCEPT_CHI",
    "ACCEPT_STRUCTURE",
    "BEST_RULES",
    "BEST_STATE_DECISION",
    "EVIDENCE_MODES",
    "IMPROVEMENT_STOP",
    "EvidencePacket",
    "FieldStats",
    "ResidualStats",
    "RunStats",
    "SHOWN_DECISIONS",
    "best_packet",
    "chi_band",
    "compute_evidence",
    "data_summary",
    "field_stats",
    "frame_stats",
    "is_accepted",
    "make_verdict",
    "misfit_rank",
    "noise_sigma",
    "plot_data",
    "plot_fit_curve",
    "plot_panel",
    "plot_residual_spectrum",
    "radial_spectrum",
    "rank_packets",
    "residual_stats",
    "selection_score",
    "sigma_map",
    "slice_chi",
]
