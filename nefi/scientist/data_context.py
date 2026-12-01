"""The recording a model file runs against, for :func:`nefi.scientist.mechanisms.data_stat`.

A model file cannot read files, but it may use statistics of the measurement it is fitted to,
per slice, as constants (the open-beam level of every projection read off detector bins that see
no object, the dark level of every frame, …). The process that executes a model file registers
the current recording here before the file is imported and before ``forward`` is called — the
experiment, the dry run of a proposal and the polish runs (:mod:`nefi.scientist.runner`), the
fixed model files of the benchmark (through the same runner), and the transfer test, where the
recording is the second one (:mod:`nefi.scientist.bench.transfer`, also in its prediction-only
mode). :func:`statistic` computes a statistic on the registered recording and remembers which
statistics were used, so the evidence can report them (:func:`used_stats`,
:func:`holdout_coverage`).

Hold-out rule: a statistic uses every observed entry of the recording, held-out ones included,
so the statistic of a held-out slice comes from that slice's own region (e.g. its outer bins).
The evidence records the share of the held-out entries that lie inside the regions a model used
(those entries are no longer fully unseen), and every distinct statistic counts as one parameter
in the score; a model may use at most :data:`MAX_DATA_STATS` of them.

Model files never import this module (``nefi.scientist`` is off limits to them); they call
``data_stat`` of :mod:`nefi.scientist.mechanisms`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

#: the statistics :func:`statistic` computes
STATS: tuple[str, ...] = ("mean", "median", "min", "max")
#: a model may use at most this many distinct statistics
MAX_DATA_STATS = 4


class DataStatError(ValueError):
    """A statistic of the recording cannot be computed (no recording, bad arguments, a slice
    without an observed entry in the region, too many distinct statistics)."""


@dataclass
class Recording:
    """The registered measurement: values (real; the modulus for complex data), observed mask,
    the device and dtype of the returned tensors, a cache and the statistics used so far."""

    y: np.ndarray
    observed: np.ndarray
    device: torch.device
    dtype: torch.dtype
    cache: dict[tuple[Any, ...], np.ndarray] = field(default_factory=dict)
    used: dict[tuple[Any, ...], dict[str, Any]] = field(default_factory=dict)


_CURRENT: Recording | None = None


def _array(a: Any) -> np.ndarray:
    if torch.is_tensor(a):
        a = a.detach().cpu()
        if a.is_complex():
            a = a.abs()
        return a.double().numpy()
    arr = np.asarray(a)
    return np.abs(arr).astype(np.float64) if np.iscomplexobj(arr) else arr.astype(np.float64)


def set_recording(
    y: Any,
    observed: Any = None,
    *,
    device: Any = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Recording:
    """Register the recording model files run against (replaces any earlier one).

    Args:
        y: the measurement (tensor or array; complex data: the modulus).
        observed: observed entries (default: all); held-out entries count as observed.
        device, dtype: where the statistics are returned (a call may override with ``like``).
    """
    global _CURRENT
    v = _array(y)
    obs = np.ones(v.shape, bool) if observed is None else _array(observed) > 0.5
    obs = np.broadcast_to(obs, v.shape) & np.isfinite(v)
    _CURRENT = Recording(v, np.asarray(obs), torch.device(device), dtype)
    return _CURRENT


def clear_recording() -> None:
    """Forget the registered recording."""
    global _CURRENT
    _CURRENT = None


def current() -> Recording | None:
    """The registered recording (``None`` outside an experiment)."""
    return _CURRENT


@contextmanager
def recording(
    y: Any, observed: Any = None, *, device: Any = "cpu", dtype: torch.dtype = torch.float32
) -> Iterator[Recording]:
    """``with recording(y, observed): ...`` registers ``y`` for the block and restores the
    previous recording afterwards."""
    global _CURRENT
    before = _CURRENT
    try:
        yield set_recording(y, observed, device=device, dtype=dtype)
    finally:
        _CURRENT = before


def _axis(a: Any, ndim: int, what: str) -> int:
    if isinstance(a, bool) or not isinstance(a, int | np.integer):
        raise DataStatError(f"{what} must be an axis index (an int), got {a!r}")
    if not -ndim <= int(a) < ndim:
        raise DataStatError(f"{what}={a} is not an axis of the data, which have {ndim} axes")
    return int(a) % ndim


def normalize(
    stat: Any,
    per: Any,
    axis: Any = None,
    edges: Any = None,
    index: Any = None,
    shape: Sequence[int] = (),
) -> tuple[str, int, int | None, int | None, tuple[int, int] | None]:
    """Check the arguments of a statistic against the data's ``shape``: ``(stat, per, axis,
    edges, index)`` with non-negative axes and an index range ``0 <= lo < hi <= n``."""
    ndim = len(shape)
    if stat not in STATS:
        raise DataStatError(f"stat must be one of {STATS}, got {stat!r}")
    if ndim < 2:
        raise DataStatError(f"data_stat needs data with at least two axes, these have {ndim}")
    p = _axis(per, ndim, "per")
    if axis is None:
        if edges is not None or index is not None:
            raise DataStatError("edges= and index= restrict the region along axis=; give axis")
        return stat, p, None, None, None
    a = _axis(axis, ndim, "axis")
    if a == p:
        raise DataStatError(f"axis={axis} is the slice axis per={per}; name another axis")
    if (edges is None) == (index is None):
        raise DataStatError("with axis=, give exactly one of edges=k or index=(lo, hi)")
    n = int(shape[a])
    if edges is not None:
        if isinstance(edges, bool) or not isinstance(edges, int | np.integer) or edges < 1:
            raise DataStatError(f"edges must be a positive int, got {edges!r}")
        k = int(edges)
        if 2 * k > n:
            raise DataStatError(f"edges={k} on both ends exceeds the {n} entries along axis {a}")
        return stat, p, a, k, None
    try:
        lo, hi = (int(v) for v in index)  # type: ignore[union-attr]
    except (TypeError, ValueError):
        raise DataStatError(f"index must be a pair (lo, hi), got {index!r}") from None
    lo, hi, _ = slice(lo, hi).indices(n)
    if not lo < hi:
        raise DataStatError(f"index={tuple(index)} selects no entry along axis {a} (length {n})")
    return stat, p, a, None, (lo, hi)


def region_mask(shape: Sequence[int], key: Sequence[Any]) -> np.ndarray:
    """The entries of the data a statistic reads (before the observed mask), for a normalized
    ``key = (stat, per, axis, edges, index)``."""
    _, _, a, k, idx = key
    shape = tuple(int(s) for s in shape)
    if a is None:
        return np.ones(shape, bool)
    n = shape[a]
    line = np.zeros(n, bool)
    if k is not None:
        line[:k] = True
        line[n - k :] = True
    else:
        line[idx[0] : idx[1]] = True
    view = [1] * len(shape)
    view[a] = n
    return np.broadcast_to(line.reshape(view), shape).copy()


def _compute(rec: Recording, key: tuple[Any, ...]) -> np.ndarray:
    stat, per = key[0], key[1]
    sel = region_mask(rec.y.shape, key) & rec.observed
    v = np.moveaxis(rec.y, per, 0).reshape(rec.y.shape[per], -1)
    m = np.moveaxis(sel, per, 0).reshape(rec.y.shape[per], -1)
    count = m.sum(1)
    empty = np.flatnonzero(count == 0)
    if empty.size:
        shown = ", ".join(str(int(i)) for i in empty[:8]) + (" …" if empty.size > 8 else "")
        raise DataStatError(
            f"data_stat({stat!r}, per={per}, axis={key[2]}, "
            + (f"edges={key[3]}" if key[3] is not None else f"index={key[4]}")
            + f"): slice(s) {shown} along axis {per} have no observed entry in the region"
            if key[2] is not None
            else f"data_stat({stat!r}, per={per}): slice(s) {shown} have no observed entry"
        )
    if stat == "mean":
        return np.where(m, v, 0.0).sum(1) / count
    masked = np.where(m, v, np.nan)
    fn = {"median": np.nanmedian, "min": np.nanmin, "max": np.nanmax}[stat]
    return np.asarray(fn(masked, axis=1), dtype=np.float64)


def statistic(
    stat: str,
    per: int,
    *,
    axis: int | None = None,
    edges: int | None = None,
    index: Sequence[int] | None = None,
    like: torch.Tensor | None = None,
) -> torch.Tensor:
    """The statistic of the registered recording per slice (see
    :func:`nefi.scientist.mechanisms.data_stat`); a constant tensor (no gradient)."""
    rec = _CURRENT
    if rec is None:
        raise DataStatError(
            "data_stat reads the measurement of the current recording and works only while an "
            "experiment, a dry run or a transfer runs the model file"
        )
    key = normalize(stat, per, axis, edges, index, rec.y.shape)
    if key not in rec.used and len(rec.used) >= MAX_DATA_STATS:
        raise DataStatError(
            f"a model may use at most {MAX_DATA_STATS} distinct data_stat statistics; this would "
            f"be the {len(rec.used) + 1}th ({', '.join(describe(k) for k in rec.used)} and "
            f"{describe(key)})"
        )
    values = rec.cache.get(key)
    if values is None:
        values = _compute(rec, key)
        rec.cache[key] = values
    rec.used.setdefault(key, spec_of(key))
    if like is not None and torch.is_tensor(like):
        device = like.device
        dtype = like.real.dtype if like.is_complex() else like.dtype
        if not dtype.is_floating_point:
            dtype = rec.dtype
    else:
        device, dtype = rec.device, rec.dtype
    return torch.as_tensor(values, dtype=dtype, device=device)


def spec_of(key: Sequence[Any]) -> dict[str, Any]:
    """A normalized key as a JSON-ready dict ``{stat, per, axis, edges, index}``."""
    stat, per, a, k, idx = key
    return {
        "stat": stat,
        "per": per,
        "axis": a,
        "edges": k,
        "index": None if idx is None else [int(idx[0]), int(idx[1])],
    }


def describe(key: Sequence[Any]) -> str:
    """``data_stat('mean', per=0, axis=1, edges=4)`` for a normalized key."""
    stat, per, a, k, idx = key
    text = f"data_stat({stat!r}, per={per}"
    if a is not None:
        text += f", axis={a}, " + (f"edges={k}" if k is not None else f"index=({idx[0]}, {idx[1]})")
    return text + ")"


def used_stats() -> list[dict[str, Any]]:
    """The distinct statistics used since the recording was registered, in order of first use,
    each ``{stat, per, axis, edges, index, call}``."""
    rec = _CURRENT
    if rec is None:
        return []
    return [{**spec, "call": describe(key)} for key, spec in rec.used.items()]


def _key(spec: dict[str, Any]) -> tuple[Any, ...]:
    idx = spec.get("index")
    return (
        spec["stat"],
        spec["per"],
        spec.get("axis"),
        spec.get("edges"),
        None if idx is None else (int(idx[0]), int(idx[1])),
    )


def holdout_coverage(stats: Sequence[dict[str, Any]], holdout: Any) -> float | None:
    """The fraction of the held-out entries that lie inside the union of the regions the
    statistics ``stats`` (:func:`used_stats`) read; ``None`` without statistics or held-out
    entries."""
    hold = _array(holdout) > 0.5
    if not stats or not hold.any():
        return None
    union = np.zeros(hold.shape, bool)
    for s in stats:
        union |= region_mask(hold.shape, _key(s))
    return float((union & hold).sum() / hold.sum())


__all__ = [
    "MAX_DATA_STATS",
    "STATS",
    "DataStatError",
    "Recording",
    "clear_recording",
    "current",
    "describe",
    "holdout_coverage",
    "normalize",
    "recording",
    "region_mask",
    "set_recording",
    "statistic",
    "used_stats",
]
