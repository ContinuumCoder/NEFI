"""Tasks for :mod:`nefi.scientist`: a measurement, a brief, and (for benchmarks) the hidden truth.

A :class:`Task` is what the agent works on: the measured data (:class:`TaskData`), a short
natural-language ``brief`` that describes the instrument as a user would (possibly incomplete or
wrong in one detail), the grid of the unknown, and a :class:`HoldoutSpec` that reserves part of
the observed entries for evidence. A benchmark task also carries a :class:`HiddenTruth` (ground
truth, the hidden mechanism, a rubric, the oracle forward model). It is never shown to the agent
and is stored in separate files, so a public task directory can be shipped without it::

    task.save("tasks/camera_blur")                       # public + hidden files
    public = Task.load("tasks/camera_blur", hidden=False)
    assert public.hidden is None

Task directory layout:

================  ===========================================================================
file              content
================  ===========================================================================
``task.yaml``     name, brief, shape, extent, field names, hold-out, budget, noise, constants
``data.npz``      ``y`` (the measurement) and ``mask`` (1 = observed) when one is given
``hidden.yaml``   mechanism, true nuisance values, rubric, oracle model source (benchmarks)
``hidden.npz``    ground-truth field(s) and other hidden arrays (benchmarks)
================  ===========================================================================
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..errors import ConfigError, ShapeError

#: version of the on-disk task format
TASK_FORMAT = 1
#: files that make up the agent-visible part of a task directory
PUBLIC_FILES: tuple[str, ...] = ("task.yaml", "data.npz")
#: files that hold the hidden truth (never read by the runner or copied into a run directory)
HIDDEN_FILES: tuple[str, ...] = ("hidden.yaml", "hidden.npz")
HOLDOUT_KINDS: tuple[str, ...] = ("random", "slices", "none")


# =============================================================================================
# helpers
# =============================================================================================
def _as_tensor(a: Any) -> torch.Tensor:
    if torch.is_tensor(a):
        return a.detach().cpu()
    return torch.as_tensor(np.asarray(a))


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def to_plain(v: Any) -> Any:
    """Convert numpy / torch scalars and arrays, tuples and paths into YAML/JSON-safe values.

    Example::

        assert to_plain({"a": np.float32(1.5), "b": (1, 2)}) == {"a": 1.5, "b": [1, 2]}
    """
    if isinstance(v, Mapping):
        return {str(k): to_plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [to_plain(x) for x in v]
    if torch.is_tensor(v):
        v = v.detach().cpu().numpy()
    if isinstance(v, np.ndarray):
        return to_plain(v.tolist())
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _yaml_dump(data: Any, path: Path) -> None:
    import yaml

    path.write_text(yaml.safe_dump(to_plain(data), sort_keys=False, allow_unicode=True))


def _yaml_load(path: Path) -> dict[str, Any]:
    import yaml

    out = yaml.safe_load(path.read_text()) or {}
    if not isinstance(out, dict):
        raise ConfigError(f"{path} does not contain a mapping")
    return out


def file_digest(paths: Sequence[Path]) -> str:
    """SHA-256 over the bytes of ``paths`` (in order) — identifies a task's public files.

    Example::

        digest = file_digest([Path("task.yaml"), Path("data.npz")])
    """
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).name.encode())
        h.update(Path(p).read_bytes())
    return h.hexdigest()


# =============================================================================================
# hold-out
# =============================================================================================
@dataclass
class HoldoutSpec:
    """Which observed entries are held out of every fit and used only for evidence.

    Args:
        kind: ``"random"`` (a fraction of the observed entries, drawn with ``seed``),
            ``"slices"`` (every ``every``-th slice along ``axis``, starting at ``offset``) or
            ``"none"``.
        fraction: held-out fraction of the observed entries (``kind="random"``).
        axis: slicing axis of the measurement (``kind="slices"``).
        every: hold out one slice in ``every`` (``kind="slices"``).
        offset: index of the first held-out slice (default ``every // 2``, an interior slice).
        seed: random-number seed (``kind="random"``).

    Example::

        HoldoutSpec(kind="random", fraction=0.1).mask((16, 16)).float().mean()    # ≈ 0.1
        HoldoutSpec(kind="slices", axis=0, every=5).mask((20, 8))[:, 0]            # rows 2, 7, …
    """

    kind: str = "random"
    fraction: float = 0.1
    axis: int = 0
    every: int = 5
    offset: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in HOLDOUT_KINDS:
            raise ConfigError(f"hold-out kind must be one of {HOLDOUT_KINDS}, got {self.kind!r}")
        if not 0.0 <= float(self.fraction) < 1.0:
            raise ConfigError(f"hold-out fraction must lie in [0, 1), got {self.fraction}")
        if int(self.every) < 2:
            raise ConfigError(f"hold-out 'every' must be >= 2, got {self.every}")
        self.fraction = float(self.fraction)
        self.axis, self.every, self.seed = int(self.axis), int(self.every), int(self.seed)

    @property
    def active(self) -> bool:
        """True when this spec holds out anything at all."""
        return self.kind == "slices" or (self.kind == "random" and self.fraction > 0)

    def mask(self, shape: Sequence[int], observed: torch.Tensor | None = None) -> torch.Tensor:
        """Boolean tensor of ``shape``: True on held-out entries (a subset of ``observed``)."""
        shape = tuple(int(s) for s in shape)
        obs = (
            torch.ones(shape, dtype=torch.bool)
            if observed is None
            else torch.broadcast_to(torch.as_tensor(observed).bool().cpu(), shape)
        )
        out = torch.zeros(shape, dtype=torch.bool)
        if self.kind == "random" and self.fraction > 0:
            idx = np.flatnonzero(obs.numpy().reshape(-1))
            n_hold = int(round(self.fraction * idx.size))
            if n_hold > 0:
                rng = np.random.default_rng(self.seed)
                chosen = rng.choice(idx, size=n_hold, replace=False)
                flat = out.view(-1)
                flat[torch.as_tensor(chosen, dtype=torch.long)] = True
        elif self.kind == "slices":
            ax = self.axis % len(shape)
            off = self.every // 2 if self.offset is None else int(self.offset)
            sel = (torch.arange(shape[ax]) - off) % self.every == 0
            view = [1] * len(shape)
            view[ax] = shape[ax]
            out = torch.broadcast_to(sel.view(view), shape).clone()
        return out & obs

    def slice_indices(self, n: int) -> list[int]:
        """Indices of the held-out slices along an axis of length ``n`` (``kind="slices"``)."""
        if self.kind != "slices":
            return []
        off = self.every // 2 if self.offset is None else int(self.offset)
        return [k for k in range(int(n)) if (k - off) % self.every == 0]

    def describe(self, shape: Sequence[int] | None = None) -> str:
        """One line for briefs and notebooks; with the data ``shape`` a slice hold-out names
        its slices (``"whole slices along axis 0 ...: 20 of 120 (indices 3, 9, ..., 117)"``)."""
        if self.kind == "random" and self.fraction > 0:
            return (
                f"{100 * self.fraction:.0f} % of the observed entries, drawn at random "
                f"(seed {self.seed}), are held out of every fit"
            )
        if self.kind == "slices":
            off = self.every // 2 if self.offset is None else self.offset
            rule = f"one in every {self.every} along axis {self.axis}, starting at {off}"
            if shape is None or not len(shape):
                return f"whole slices ({rule}) are held out of every fit"
            n = int(tuple(shape)[self.axis % len(shape)])
            idx = self.slice_indices(n)
            if not idx:
                return f"no slice is held out ({rule}; the data have {n} slices on that axis)"
            head = [str(k) for k in (idx[:4] if len(idx) > 5 else idx)]
            shown = ", ".join(head) + (f", …, {idx[-1]}" if len(idx) > 5 else "")
            return (
                f"whole slices along axis {self.axis} of the data are held out of every fit: "
                f"{len(idx)} of {n} (indices {shown}; {rule})"
            )
        return "no entries are held out"

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @staticmethod
    def from_dict(d: Mapping[str, Any] | None) -> HoldoutSpec:
        d = dict(d or {})
        allowed = {f.name for f in fields(HoldoutSpec)}
        unknown = sorted(set(d) - allowed)
        if unknown:
            raise ConfigError(f"unknown hold-out keys {unknown}; allowed: {sorted(allowed)}")
        return HoldoutSpec(**d)


# =============================================================================================
# data and hidden truth
# =============================================================================================
@dataclass
class TaskData:
    """The measurement the agent sees.

    Args:
        y: the measurement (any shape the instrument produces; real or complex).
        mask: 1/0 observed entries (broadcastable to ``y``), ``None`` = everything observed.
        noise_std: known noise standard deviation, ``None`` if it has to be estimated.
        known: constants the brief may refer to (pixel size, wavelength, view angles, …).
        noise_model: the noise model of the instrument as its user would know it (a camera's
            photon-transfer curve, a counting detector), in the ``NOISE`` syntax of model files
            (:func:`~nefi.scientist.model_spec.parse_noise`): ``"poisson"``, ``"gaussian"`` or
            ``{"kind": "affine", "a", "b"}`` / ``{"kind": "poisson_gaussian", "gain", "read"}``.
            It is public: the task prompt passes it on as a hint, experiments use it for
            ``NOISE = "auto"``, and the benchmark's predictive χ uses it. ``None`` (the default)
            says nothing about the noise.

    Example::

        data = TaskData(torch.rand(16, 16), noise_std=0.01, known={"pixel_um": 0.65})
    """

    y: torch.Tensor
    mask: torch.Tensor | None = None
    noise_std: float | None = None
    known: dict[str, Any] = field(default_factory=dict)
    noise_model: str | dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self.y = _as_tensor(self.y)
        if self.mask is not None:
            m = _as_tensor(self.mask)
            try:
                torch.broadcast_shapes(tuple(m.shape), tuple(self.y.shape))
            except RuntimeError as e:
                raise ShapeError(
                    f"mask shape {tuple(m.shape)} does not broadcast to the data shape "
                    f"{tuple(self.y.shape)}"
                ) from e
            self.mask = m
        if self.noise_std is not None:
            self.noise_std = float(self.noise_std)
            if not (math.isfinite(self.noise_std) and self.noise_std > 0):
                raise ConfigError(f"noise_std must be a positive number, got {self.noise_std}")
        self.known = dict(self.known or {})
        if self.noise_model is not None:
            from .model_spec import parse_noise

            nm, errors = parse_noise(
                dict(self.noise_model)
                if isinstance(self.noise_model, Mapping)
                else self.noise_model
            )
            if errors or nm in ("auto", "robust") or isinstance(nm, float):
                raise ConfigError(
                    "a task's noise_model is 'gaussian', 'poisson' or a signal-dependent model "
                    '({"kind": "affine", "a", "b"} or {"kind": "poisson_gaussian", "gain", '
                    f'"read"}}); a known constant σ goes to noise_std. Got {self.noise_model!r}'
                    + (f" ({errors[0]})" if errors else "")
                )
            self.noise_model = nm

    def observed(self) -> torch.Tensor:
        """Boolean tensor of ``y.shape``: True on observed entries."""
        if self.mask is None:
            return torch.ones(tuple(self.y.shape), dtype=torch.bool)
        m = self.mask.real if self.mask.is_complex() else self.mask
        return torch.broadcast_to(m > 0.5, tuple(self.y.shape)).clone()


@dataclass
class HiddenTruth:
    """What the agent must never see: the ground truth and the hidden physics of a benchmark task.

    Args:
        gt: ground-truth field (tensor) or fields (``{name: tensor}``).
        mechanism: the hidden mechanism in words ("Gaussian PSF + gain + offset").
        params: true nuisance values in natural units (``{"sigma_psf": 1.8, …}``).
        rubric: task rubric used by the benchmark (tolerances, structural checks).
        oracle_source: the true forward model written as a model file.
        arrays: further hidden arrays (true PSF, clean measurement, …).
        extra: further YAML-safe hidden metadata.

    Example::

        hidden = HiddenTruth(gt=x_true, mechanism="Gaussian PSF", params={"sigma_psf": 1.8})
    """

    gt: torch.Tensor | dict[str, torch.Tensor] | None = None
    mechanism: str = ""
    params: dict[str, float] = field(default_factory=dict)
    rubric: dict[str, Any] = field(default_factory=dict)
    oracle_source: str | None = None
    arrays: dict[str, torch.Tensor] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.gt, Mapping):
            self.gt = {str(k): _as_tensor(v) for k, v in self.gt.items()}
        elif self.gt is not None:
            self.gt = _as_tensor(self.gt)
        self.arrays = {str(k): _as_tensor(v) for k, v in (self.arrays or {}).items()}

    def field(self, name: str = "x") -> torch.Tensor | None:
        """Ground truth of field ``name`` (the tensor itself when a single field was given)."""
        if isinstance(self.gt, dict):
            return self.gt.get(name)
        return self.gt


# =============================================================================================
# task
# =============================================================================================
@dataclass(kw_only=True)
class Task:
    """A one-shot inverse problem whose forward model is (partly) unknown.

    Construct with keywords. ``hidden`` is never shown to the agent: :meth:`public` drops it and
    :meth:`save` writes it to separate files.

    Args:
        name: task name (also the default run-directory name).
        brief: the instrument as a user would describe it; may omit a mechanism.
        shape: grid of the unknown field.
        data: the measurement (:class:`TaskData`).
        extent: physical ``(lo, hi)`` per axis of the unknown (default: nefi's isotropic unit
            box).
        field_names: name(s) of the unknown field(s); the first one is the primary field.
        holdout: entries held out of every fit for evidence (:class:`HoldoutSpec`).
        budget: nefi budget of each experiment (``"quick" | "default" | "thorough"`` or steps).
        hidden: the hidden truth (:class:`HiddenTruth`), benchmarks only.
        meta: free-form public metadata (generator, seed, units, …).

    Example::

        task = Task(name="blur16", brief="A camera; pixel values are proportional to emission.",
                    shape=(16, 16), data=TaskData(y))
        task.save(tmp / "blur16")
        assert Task.load(tmp / "blur16").name == "blur16"
    """

    name: str
    brief: str
    shape: tuple[int, ...]
    data: TaskData
    extent: tuple[tuple[float, float], ...] | None = None
    field_names: tuple[str, ...] = ("x",)
    holdout: HoldoutSpec = field(default_factory=HoldoutSpec)
    budget: str | int = "default"
    hidden: HiddenTruth | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = str(self.name)
        if not self.name or any(c in self.name for c in "/\\\0"):
            raise ConfigError(f"task name {self.name!r} must be non-empty and contain no '/'")
        self.shape = tuple(int(s) for s in self.shape)
        if not self.shape or any(s < 1 for s in self.shape):
            raise ShapeError(f"task shape must be a tuple of positive ints, got {self.shape}")
        if self.extent is not None:
            ext = tuple((float(lo), float(hi)) for lo, hi in self.extent)
            if len(ext) != len(self.shape):
                raise ShapeError(
                    f"extent has {len(ext)} axes but the shape {self.shape} has {len(self.shape)}"
                )
            self.extent = ext
        self.field_names = tuple(str(f) for f in self.field_names) or ("x",)
        if isinstance(self.holdout, Mapping):
            self.holdout = HoldoutSpec.from_dict(self.holdout)
        if isinstance(self.data, Mapping):
            self.data = TaskData(**self.data)
        if not isinstance(self.data, TaskData):
            raise ConfigError("Task.data must be a TaskData")
        if isinstance(self.budget, str):
            if self.budget not in ("quick", "default", "thorough") and not self.budget.isdigit():
                raise ConfigError(
                    f"task budget must be 'quick', 'default', 'thorough' or a step count, got "
                    f"{self.budget!r}"
                )
            if self.budget.isdigit():
                self.budget = int(self.budget)
        elif isinstance(self.budget, bool) or int(self.budget) < 1:
            raise ConfigError(f"an integer task budget must be >= 1 step, got {self.budget}")
        self.meta = dict(self.meta or {})

    # ---- masks ------------------------------------------------------------------------------
    @property
    def field_name(self) -> str:
        """The primary unknown (the ``x`` passed to ``forward(x, p)``)."""
        return self.field_names[0]

    def observed_mask(self) -> torch.Tensor:
        """True on observed entries of the measurement."""
        return self.data.observed()

    def holdout_mask(self) -> torch.Tensor:
        """True on held-out entries (a deterministic subset of the observed entries)."""
        return self.holdout.mask(tuple(self.data.y.shape), self.observed_mask())

    def fit_mask(self) -> torch.Tensor:
        """True on the entries every fit uses (observed and not held out)."""
        return self.observed_mask() & ~self.holdout_mask()

    # ---- views ------------------------------------------------------------------------------
    def public(self) -> Task:
        """The agent-visible task: the same task without :attr:`hidden`."""
        return replace(self, hidden=None, meta=copy.deepcopy(self.meta))

    @property
    def real_data(self) -> bool:
        """True for a recording of a real instrument (``meta["real_data"]``): nothing planted."""
        return bool(self.meta.get("real_data", False))

    def summary(self) -> dict[str, Any]:
        """Agent-visible description (brief, shapes, noise, constants, hold-out, budget)."""
        y = self.data.y
        obs = self.observed_mask()
        data: dict[str, Any] = {
            "shape": list(y.shape),
            "dtype": str(y.dtype).replace("torch.", ""),
            "complex": bool(y.is_complex()),
            "observed_fraction": float(obs.float().mean()),
            "noise_std": self.data.noise_std,
        }
        if self.data.noise_model is not None:
            data["noise_model"] = to_plain(self.data.noise_model)
        return {
            "name": self.name,
            "brief": self.brief,
            "unknown": {
                "field_names": list(self.field_names),
                "shape": list(self.shape),
                "extent": None if self.extent is None else [list(e) for e in self.extent],
            },
            "data": data,
            "known": to_plain(self.data.known),
            "holdout": self.holdout.describe(tuple(y.shape)),
            "holdout_kind": self.holdout.kind if self.holdout.active else "none",
            "budget": self.budget,
            "real_data": self.real_data,
        }

    # ---- persistence ------------------------------------------------------------------------
    def to_yaml_dict(self) -> dict[str, Any]:
        """The content of ``task.yaml`` (``data.noise_model`` only when the task declares one)."""
        y = self.data.y
        data: dict[str, Any] = {
            "shape": list(y.shape),
            "dtype": str(y.dtype).replace("torch.", ""),
            "complex": bool(y.is_complex()),
            "has_mask": self.data.mask is not None,
            "noise_std": self.data.noise_std,
            "known": to_plain(self.data.known),
        }
        if self.data.noise_model is not None:
            data["noise_model"] = to_plain(self.data.noise_model)
        return {
            "format": TASK_FORMAT,
            "name": self.name,
            "brief": self.brief,
            "shape": list(self.shape),
            "extent": None if self.extent is None else [list(e) for e in self.extent],
            "field_names": list(self.field_names),
            "holdout": self.holdout.to_dict(),
            "budget": self.budget,
            "data": data,
            "meta": to_plain(self.meta),
        }

    def save(self, directory: str | Path, *, include_hidden: bool = True) -> Path:
        """Write the task directory (see the module docstring for the layout).

        The hidden truth goes to ``hidden.yaml`` / ``hidden.npz`` only when ``include_hidden``
        is true and the task has one; saving without it removes stale hidden files, so
        ``task.public().save(d)`` always leaves a directory that is safe to ship.

        Returns:
            The directory.
        """
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        _yaml_dump(self.to_yaml_dict(), d / "task.yaml")
        arrays = {"y": _to_numpy(self.data.y)}
        if self.data.mask is not None:
            arrays["mask"] = _to_numpy(self.data.mask)
        with open(d / "data.npz", "wb") as f:
            np.savez_compressed(f, **arrays)
        if include_hidden and self.hidden is not None:
            self._save_hidden(d)
        else:
            for name in HIDDEN_FILES:
                (d / name).unlink(missing_ok=True)
        return d

    def _save_hidden(self, d: Path) -> None:
        h = self.hidden
        assert h is not None
        meta = {
            "format": TASK_FORMAT,
            "mechanism": h.mechanism,
            "params": to_plain(h.params),
            "rubric": to_plain(h.rubric),
            "oracle_source": h.oracle_source,
            "extra": to_plain(h.extra),
            "gt_kind": "dict"
            if isinstance(h.gt, dict)
            else ("tensor" if h.gt is not None else None),
        }
        _yaml_dump(meta, d / "hidden.yaml")
        arrays: dict[str, np.ndarray] = {}
        if isinstance(h.gt, dict):
            arrays.update({f"gt__{k}": _to_numpy(v) for k, v in h.gt.items()})
        elif h.gt is not None:
            arrays["gt"] = _to_numpy(h.gt)
        arrays.update({f"arr__{k}": _to_numpy(v) for k, v in h.arrays.items()})
        with open(d / "hidden.npz", "wb") as f:
            np.savez_compressed(f, **arrays)

    @classmethod
    def load(cls, directory: str | Path, *, hidden: bool = True) -> Task:
        """Read a task directory; ``hidden=False`` never opens the hidden files."""
        d = Path(directory)
        if not (d / "task.yaml").is_file() or not (d / "data.npz").is_file():
            raise ConfigError(f"{d} is not a task directory (needs task.yaml and data.npz)")
        meta = _yaml_load(d / "task.yaml")
        fmt = int(meta.get("format", TASK_FORMAT))
        if fmt > TASK_FORMAT:
            raise ConfigError(f"{d}/task.yaml has format {fmt}; this nefi reads <= {TASK_FORMAT}")
        with np.load(d / "data.npz", allow_pickle=False) as z:
            y = torch.from_numpy(np.array(z["y"]))
            mask = torch.from_numpy(np.array(z["mask"])) if "mask" in z.files else None
        dmeta = dict(meta.get("data") or {})
        data = TaskData(
            y,
            mask,
            dmeta.get("noise_std"),
            dict(dmeta.get("known") or {}),
            dmeta.get("noise_model"),
        )
        task = cls(
            name=meta["name"],
            brief=meta.get("brief", ""),
            shape=tuple(meta["shape"]),
            data=data,
            extent=None if meta.get("extent") is None else tuple(map(tuple, meta["extent"])),
            field_names=tuple(meta.get("field_names") or ("x",)),
            holdout=HoldoutSpec.from_dict(meta.get("holdout")),
            budget=meta.get("budget", "default"),
            meta=dict(meta.get("meta") or {}),
        )
        if hidden and (d / "hidden.yaml").is_file():
            task.hidden = _load_hidden(d)
        return task

    @staticmethod
    def has_hidden(directory: str | Path) -> bool:
        """True when ``directory`` contains hidden-truth files."""
        return any((Path(directory) / n).exists() for n in HIDDEN_FILES)


def _load_hidden(d: Path) -> HiddenTruth:
    meta = _yaml_load(d / "hidden.yaml")
    gt: Any = None
    arrays: dict[str, torch.Tensor] = {}
    if (d / "hidden.npz").is_file():
        with np.load(d / "hidden.npz", allow_pickle=False) as z:
            loaded = {k: torch.from_numpy(np.array(z[k])) for k in z.files}
        if "gt" in loaded:
            gt = loaded["gt"]
        fields_ = {k[4:]: v for k, v in loaded.items() if k.startswith("gt__")}
        if fields_:
            gt = fields_
        arrays = {k[5:]: v for k, v in loaded.items() if k.startswith("arr__")}
    return HiddenTruth(
        gt=gt,
        mechanism=meta.get("mechanism", "") or "",
        params=dict(meta.get("params") or {}),
        rubric=dict(meta.get("rubric") or {}),
        oracle_source=meta.get("oracle_source"),
        arrays=arrays,
        extra=dict(meta.get("extra") or {}),
    )


def copy_public(src: str | Path, dst: str | Path) -> Path:
    """Copy only the public files of a task directory (``task.yaml``, ``data.npz``) to ``dst``.

    The bytes are copied unchanged; hidden files are never read or copied, and stale ones in
    ``dst`` are removed.

    Example::

        copy_public("tasks/camera_blur", "runs/scientist/camera_blur/run1/task")
    """
    import shutil

    src, dst = Path(src), Path(dst)
    for name in PUBLIC_FILES:
        if not (src / name).is_file():
            raise ConfigError(f"{src} is not a task directory: {name} is missing")
    dst.mkdir(parents=True, exist_ok=True)
    for name in PUBLIC_FILES:
        shutil.copyfile(src / name, dst / name)
    for name in HIDDEN_FILES:
        (dst / name).unlink(missing_ok=True)
    return dst


__all__ = [
    "HIDDEN_FILES",
    "PUBLIC_FILES",
    "HiddenTruth",
    "HoldoutSpec",
    "Task",
    "TaskData",
    "copy_public",
    "file_digest",
    "to_plain",
]
