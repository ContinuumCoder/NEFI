'''The contract for agent-written forward models: static validation, loading, nuisance parameters.

A model file is one small Python module (:data:`EXAMPLE_SOURCE` is a complete one)::

    """The hypothesis, in words: what the instrument does to the unknown."""
    import torch

    PARAMS = {"sigma_psf": {"init": 1.5, "min": 0.3, "max": 6.0, "log": True}}
    PRIOR = "nonnegative + piecewise_constant"
    NOISE = "auto"
    REPRESENTATION = "neural"

    def forward(x, p):          # x: the unknown field, p: {name: 0-d tensor} in natural units
        ...
        return y_pred           # the predicted measurement, shaped like the data

:func:`validate` checks a file **without executing it** and returns a :class:`ModelSpec`:

* imports only from ``torch``, ``math``, ``numpy``, ``nefi`` and ``typing`` (and
  ``__future__``), plus the building blocks of :mod:`nefi.scientist.mechanisms`
  (``from nefi.scientist.mechanisms import …`` or ``import nefi.scientist.mechanisms as mech``);
  no relative or star imports;
* no I/O and no dynamic code: ``open``, ``exec``, ``eval``, ``compile``, ``__import__``,
  ``getattr`` / ``setattr`` / ``delattr``, ``globals`` / ``locals`` / ``vars``, ``input``, … are
  rejected, as are file readers and writers of the allowed libraries (``torch.load``,
  ``numpy.save``, …);
* no access to ``os``, ``sys``, ``subprocess``, ``socket``, ``importlib``, ``shutil``,
  ``pathlib`` (or other system modules) through attributes, no private or dunder attributes,
  and no assignments into imported modules;
* ``PARAMS``, ``PRIOR``, ``NOISE``, ``REPRESENTATION``, ``BUDGET`` and ``WARM_START`` are
  literal constants assigned once at top level (defaults: ``{}``, ``"nonnegative"``, ``"auto"``,
  ``"neural"``, for ``BUDGET`` the budget of the task — a ``BUDGET`` can only lower it — and no
  warm start; ``WARM_START = "v3"`` starts the inversion from the stored solution of model
  ``v3``: its field and the ``PARAMS`` of the same name); every parameter
  has finite bounds ``min < max`` (``min > 0`` with ``log: true``) and ``min <= init <= max``;
  the prior parses in nefi's prior DSL; ``NOISE`` is a noise-model name, a known σ, or a
  signal-dependent model ``{"kind": "affine", "a": a, "b": b}`` (σ = a + b·|y_pred|) or
  ``{"kind": "poisson_gaussian", "gain": g, "read": r}`` (σ² = g·max(y_pred, 0) + r²)
  (:func:`parse_noise`);
* ``forward(x, p)`` is defined at top level.

Bounded parameters are optimized through a sigmoid (in log space when ``log: true``) inside
:class:`NuisanceForward`, so the optimizer can never leave the box; estimates are reported in
natural units. :func:`load_module` executes a validated file with a restricted set of builtins
and an import guard; only the sandboxed runner calls it.
'''

from __future__ import annotations

import ast
import builtins as _builtins
import hashlib
import linecache
import math
import re
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from ..errors import NefiError

#: top-level packages a model file may import
ALLOWED_IMPORTS: tuple[str, ...] = ("torch", "math", "numpy", "nefi", "typing")
_ALSO_ALLOWED = ("__future__",)
#: the building blocks a model file may import besides the packages above
MECHANISMS_MODULE = "nefi.scientist.mechanisms"
_MECHANISMS_PARENT, _MECHANISMS_NAME = MECHANISMS_MODULE.rsplit(".", 1)
#: the literal constants of the contract and their defaults
CONTRACT_DEFAULTS: dict[str, Any] = {
    "PARAMS": {},
    "PRIOR": "nonnegative",
    "NOISE": "auto",
    "REPRESENTATION": "neural",
    "BUDGET": None,  # None: the budget of the task (a BUDGET can only lower it)
    "WARM_START": None,  # None: a cold start; "v3": start from the stored solution of v3
}
_MODEL_ID = re.compile(r"^(?:model_)?v?(\d+)(?:\.py)?$", re.IGNORECASE)
CONTRACT_NAMES: tuple[str, ...] = tuple(CONTRACT_DEFAULTS)
NOISE_MODELS: tuple[str, ...] = ("auto", "gaussian", "poisson", "robust")
_NOISE_ALIASES = {"huber": "robust", "mse": "gaussian", "l2": "gaussian"}
#: signal-dependent noise models of ``NOISE = {"kind": ..., ...}`` and their numeric keys:
#: ``affine``: σ = a + b·|y_pred|; ``poisson_gaussian``: σ² = gain·max(y_pred, 0) + read²
SIGNAL_NOISE_KEYS: dict[str, tuple[str, str]] = {
    "affine": ("a", "b"),
    "poisson_gaussian": ("gain", "read"),
}
REPRESENTATIONS: tuple[str, ...] = ("neural", "hash", "grid", "lowrank")
BUDGET_NAMES: tuple[str, ...] = ("quick", "default", "thorough")
#: at most this many nuisance parameters per model
MAX_PARAMS = 12
#: an estimate within this fraction of its bracket from an edge is reported as at the bound
#: (measured in the parameter's own coordinate: log space for ``log: true``)
AT_BOUND_TOL = 0.05
#: model files larger than this are rejected
MAX_SOURCE_BYTES = 64_000

#: system modules: never importable, never reachable through an attribute
SYSTEM_MODULES = frozenset(
    {
        "os", "sys", "subprocess", "socket", "importlib", "shutil", "pathlib", "builtins",
        "ctypes", "pickle", "marshal", "io", "tempfile", "glob", "multiprocessing", "threading",
        "concurrent", "signal", "resource", "inspect", "gc", "code", "codeop", "runpy", "pty",
        "select", "selectors", "asyncio", "http", "urllib", "ftplib", "smtplib", "ssl",
        "requests", "webbrowser", "platform", "sysconfig", "site", "atexit", "weakref",
        "traceback", "linecache", "zipfile", "tarfile", "shelve", "sqlite3", "dbm", "posix",
        "nt", "fcntl", "mmap",
    }
)  # fmt: skip
#: attribute names that reach I/O, compilation, processes or nefi's own drivers
FORBIDDEN_ATTRS = SYSTEM_MODULES | frozenset(
    {
        "hub", "cpp_extension", "load_library", "load", "loads", "save", "savez",
        "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile",
        "from_file", "memmap", "open_memmap", "npyio", "serialization", "load_config",
        "save_config", "system", "popen", "spawn", "compile", "distributed", "package",
        "tensorboard", "onnx", "DataLoader", "ctypeslib", "write_text", "write_bytes",
        "read_text", "read_bytes", "savefig", "imsave", "imread", "urlopen", "scientist",
        "cli", "bench", "viz", "f_globals", "f_locals", "f_back", "gi_frame", "cr_frame",
        "tb_frame", "func_globals",
    }
)  # fmt: skip
#: builtins a model file may not name
FORBIDDEN_BUILTINS = frozenset(
    {
        "exec", "eval", "compile", "open", "__import__", "getattr", "setattr", "delattr",
        "globals", "locals", "vars", "input", "breakpoint", "help", "exit", "quit",
        "memoryview", "__builtins__", "__loader__", "__spec__", "__file__", "__build_class__",
    }
)  # fmt: skip
#: builtins available while a model file runs (everything else is absent)
SAFE_BUILTINS: tuple[str, ...] = (
    "abs", "all", "any", "bool", "callable", "chr", "complex", "dict", "dir", "divmod",
    "enumerate", "filter", "float", "format", "frozenset", "hasattr", "hash", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next", "object",
    "ord", "pow", "print", "property", "range", "repr", "reversed", "round", "set", "slice",
    "sorted", "staticmethod", "classmethod", "str", "sum", "super", "tuple", "type", "zip",
    "NotImplemented", "Ellipsis", "__build_class__", "ArithmeticError", "AssertionError",
    "AttributeError", "Exception", "FloatingPointError", "IndexError", "KeyError",
    "LookupError", "NotImplementedError", "OverflowError", "RuntimeError", "StopIteration",
    "TypeError", "ValueError", "ZeroDivisionError", "Warning", "UserWarning", "RuntimeWarning",
)  # fmt: skip

DESIGN_EXAMPLE = '''"""One paragraph: the hypothesis, in words."""
import torch, math
import nefi                       # allowed: torch, math, numpy, nefi, typing

PARAMS = {                        # nuisance parameters nefi estimates jointly with the field
    "sigma_psf": {"init": 1.5, "min": 0.3, "max": 6.0, "log": True},
    "offset":    {"init": 0.0, "min": -1.0, "max": 1.0},
}
PRIOR = "nonnegative + piecewise_constant"   # nefi prior DSL (one head prior + penalties)
NOISE = "auto"                    # "auto" | "gaussian" | "poisson" | "robust" | float sigma |
                                  # {"kind": "affine", "a": a, "b": b} |
                                  # {"kind": "poisson_gaussian", "gain": g, "read": r}
REPRESENTATION = "neural"         # "neural" | "hash" | "grid" | "lowrank"
BUDGET = "default"                # may only lower the task budget

def forward(x, p):                # x: field tensor of task.shape, p: dict name -> 0-d tensor
    ...
    return y_pred                 # must match task.data.y.shape (real; complex allowed)
'''
"""The contract sketch of the design document (validates; its body is a placeholder)."""

EXAMPLE_SOURCE = '''"""The camera blurs the emission with a Gaussian point-spread function of
unknown width and adds a constant offset; otherwise pixel values are proportional to the
emission."""
import torch

PARAMS = {
    "sigma_psf": {"init": 1.5, "min": 0.3, "max": 6.0, "log": True},
    "offset": {"init": 0.0, "min": -1.0, "max": 1.0},
}
PRIOR = "nonnegative + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"


def gaussian_blur(x, sigma):
    """Separable Gaussian blur of a 2-D image with zero padding."""
    radius = 18  # three widths at the largest allowed sigma
    r = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (r / sigma) ** 2)
    k = k / k.sum()
    y = torch.nn.functional.conv2d(x[None, None], k.view(1, 1, -1, 1), padding=(radius, 0))
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1), padding=(0, radius))
    return y[0, 0]


def forward(x, p):
    return gaussian_blur(x, p["sigma_psf"]) + p["offset"]
'''
"""A complete, runnable model file (2-D Gaussian blur plus offset)."""


class ModelValidationError(NefiError, ValueError):
    """A model file breaks the contract; :attr:`errors` lists every problem found."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = list(errors)
        super().__init__("invalid model file:\n" + "\n".join(f"- {e}" for e in self.errors))


# =============================================================================================
# parameters
# =============================================================================================
@dataclass(frozen=True)
class ParamSpec:
    """A bounded nuisance parameter ``min <= value <= max`` (log-uniform scale when ``log``).

    The optimizer works on an unbounded raw value ``h``; the natural value is
    ``min + (max − min)·σ(h)`` (or ``exp`` of the same map in log space), so it cannot leave
    the box.

    Example::

        s = ParamSpec("sigma", init=1.5, min=0.3, max=6.0, log=True)
        assert abs(s.from_raw(s.to_raw(2.0)) - 2.0) < 1e-6
    """

    name: str
    init: float
    min: float
    max: float
    log: bool = False
    #: a quantity that legitimately changes between recordings of the same instrument (open-beam
    #: level, ambient offset, flash amplitude or timing); frozen parameters are the others
    per_scan: bool = False

    def _ends(self) -> tuple[float, float]:
        return (math.log(self.min), math.log(self.max)) if self.log else (self.min, self.max)

    def fraction(self, value: float) -> float:
        """Position of ``value`` in the box, 0 at ``min`` and 1 at ``max``."""
        lo, hi = self._ends()
        v = math.log(max(value, 1e-300)) if self.log else float(value)
        return (v - lo) / (hi - lo)

    def to_raw(self, value: float | None = None) -> float:
        """Raw (pre-sigmoid) value for ``value`` (default: ``init``), kept inside the box."""
        u = min(max(self.fraction(self.init if value is None else value), 1e-4), 1.0 - 1e-4)
        return math.log(u / (1.0 - u))

    def from_raw(self, raw: float) -> float:
        lo, hi = self._ends()
        v = lo + (hi - lo) / (1.0 + math.exp(-raw))
        return math.exp(v) if self.log else v

    def natural(self, raw: torch.Tensor) -> torch.Tensor:
        """Differentiable natural value of a raw tensor."""
        lo, hi = self._ends()
        v = lo + (hi - lo) * torch.sigmoid(raw)
        return torch.exp(v) if self.log else v

    def at_bound(self, value: float, tol: float = AT_BOUND_TOL) -> str | None:
        """``"min"`` / ``"max"`` when ``value`` lies within ``tol`` (a fraction of the box, 5 % by
        default) of an edge, measured in the transformed coordinate (log space when ``log``),
        else None."""
        u = self.fraction(value)
        return "min" if u <= tol else ("max" if u >= 1.0 - tol else None)

    def to_dict(self) -> dict[str, Any]:
        d = {"init": self.init, "min": self.min, "max": self.max, "log": self.log}
        if self.per_scan:
            d["per_scan"] = True
        return d


# =============================================================================================
# model spec
# =============================================================================================
@dataclass
class ModelSpec:
    """A validated model file and its literal contract constants.

    Attributes:
        source: the module source.
        hypothesis: the module docstring (the hypothesis in words).
        params: bounded nuisance parameters by name.
        prior: nefi prior DSL string.
        noise: ``"auto" | "gaussian" | "poisson" | "robust"``, a known σ, or a signal-dependent
            model ``{"kind": "affine", "a", "b"}`` / ``{"kind": "poisson_gaussian", "gain",
            "read"}`` (:func:`parse_noise`).
        representation: ``"neural" | "hash" | "grid" | "lowrank"``.
        budget: nefi budget of the experiment (it can only lower the task budget; ``None``:
            the task budget).
        model_id: id assigned when the model was proposed (``"v1"``, …).
        warnings: non-fatal remarks (missing docstring, unused parameters, …).
        warm_start: id of an earlier model whose stored solution starts this one (``None``: a
            cold start).
    """

    source: str
    hypothesis: str
    params: dict[str, ParamSpec]
    prior: str
    noise: str | float | dict[str, Any]
    representation: str
    budget: str | int | None  # None: the task budget
    model_id: str | None = None
    warnings: list[str] = field(default_factory=list)
    warm_start: str | None = None

    @property
    def sha256(self) -> str:
        """Hash of the source (identical files get the same hash)."""
        return hashlib.sha256(self.source.encode()).hexdigest()

    @property
    def n_params(self) -> int:
        return len(self.params)

    def summary(self) -> dict[str, Any]:
        """Compact description for the agent and the notebook."""
        return {
            "model_id": self.model_id,
            "hypothesis": self.hypothesis,
            "params": {k: v.to_dict() for k, v in self.params.items()},
            "prior": self.prior,
            "noise": self.noise,
            "representation": self.representation,
            "budget": self.budget,
            "warm_start": self.warm_start,
            "n_params": self.n_params,
            "lines": self.source.count("\n") + 1,
            "warnings": list(self.warnings),
        }

    def to_dict(self) -> dict[str, Any]:
        d = self.summary()
        d["source"] = self.source
        d["sha256"] = self.sha256
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> ModelSpec:
        return ModelSpec(
            source=d["source"],
            hypothesis=d.get("hypothesis", ""),
            params={k: ParamSpec(k, **v) for k, v in (d.get("params") or {}).items()},
            prior=d.get("prior", CONTRACT_DEFAULTS["PRIOR"]),
            noise=parse_noise(d.get("noise", CONTRACT_DEFAULTS["NOISE"]))[0],
            representation=d.get("representation", CONTRACT_DEFAULTS["REPRESENTATION"]),
            budget=d.get("budget", CONTRACT_DEFAULTS["BUDGET"]),
            model_id=d.get("model_id"),
            warnings=list(d.get("warnings") or []),
            warm_start=d.get("warm_start"),
        )


# =============================================================================================
# static checks
# =============================================================================================
def _root_name(node: ast.AST) -> str | None:
    while isinstance(node, ast.Attribute | ast.Subscript):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _import_bound_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                names.add(a.asname or a.name)
    return names


class _SafetyChecker(ast.NodeVisitor):
    """Collects every violation of the safety rules (with line numbers)."""

    def __init__(self, module_names: set[str]) -> None:
        self.errors: list[str] = []
        self.module_names = module_names

    def _err(self, node: ast.AST, msg: str) -> None:
        self.errors.append(f"line {getattr(node, 'lineno', '?')}: {msg}")

    def _check_module(self, node: ast.AST, name: str) -> None:
        parts = name.split(".")
        if parts[0] not in ALLOWED_IMPORTS + _ALSO_ALLOWED:
            self._err(
                node,
                f"import of {name!r} is not allowed (model files may import only "
                f"{', '.join(ALLOWED_IMPORTS)})",
            )
            return
        bad = [p for p in parts[1:] if p in FORBIDDEN_ATTRS or p.startswith("_")]
        if bad:
            self._err(node, f"import of {name!r} is not allowed ({bad[0]!r} is off limits)")

    def visit_Import(self, node: ast.Import) -> None:
        for a in node.names:
            if a.name == MECHANISMS_MODULE:
                if not a.asname:  # nefi.scientist.<…> attributes are off limits
                    self._err(
                        node,
                        f"write 'from {MECHANISMS_MODULE} import …' or 'import "
                        f"{MECHANISMS_MODULE} as mech'",
                    )
                continue
            self._check_module(node, a.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self._err(node, "relative imports are not allowed")
            return
        if node.module == _MECHANISMS_PARENT and all(
            a.name == _MECHANISMS_NAME for a in node.names
        ):
            return  # from nefi.scientist import mechanisms
        if node.module != MECHANISMS_MODULE:
            self._check_module(node, node.module or "")
        for a in node.names:
            if a.name == "*":
                self._err(node, "star imports are not allowed; import names explicitly")
            elif a.name in FORBIDDEN_ATTRS or a.name in FORBIDDEN_BUILTINS:
                self._err(node, f"importing {a.name!r} is not allowed in model files")
            elif a.name.startswith("_") and node.module != "__future__":
                self._err(node, f"importing private name {a.name!r} is not allowed")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_BUILTINS:
            self._err(node, f"{node.id!r} is not allowed in model files (no I/O or dynamic code)")
        elif node.id in SYSTEM_MODULES:
            self._err(node, f"{node.id!r} (a system module) is not available in model files")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        a = node.attr
        if a.startswith("_") and a != "__init__":
            self._err(node, f"private attribute '.{a}' is not allowed in model files")
        elif a in FORBIDDEN_ATTRS:
            self._err(
                node,
                f"attribute '.{a}' is not allowed in model files (no file I/O, system access, "
                "compilation or processes)",
            )
        if isinstance(node.ctx, ast.Store | ast.Del) and _root_name(node) in self.module_names:
            self._err(
                node,
                f"assigning to '{ast.unparse(node)}' would modify an imported module; use a "
                "local variable",
            )
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Store | ast.Del) and _root_name(node) in self.module_names:
            self._err(node, f"assigning to '{ast.unparse(node)}' would modify an imported module")
        self.generic_visit(node)

    def _async(self, node: ast.AST) -> None:
        self._err(node, "async code is not allowed in model files")
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_AsyncFor = visit_AsyncWith = visit_Await = _async


def _literal(node: ast.AST, name: str, errors: list[str]) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        errors.append(
            f"line {getattr(node, 'lineno', '?')}: {name} must be a literal constant (numbers, "
            "strings, True/False and dicts; no expressions, names or calls)"
        )
        return None


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v))


def _parse_params(obj: Any, errors: list[str]) -> dict[str, ParamSpec]:
    if not isinstance(obj, dict):
        errors.append("PARAMS must be a dict {name: {'init': …, 'min': …, 'max': …, 'log': …}}")
        return {}
    if len(obj) > MAX_PARAMS:
        errors.append(f"PARAMS has {len(obj)} entries; at most {MAX_PARAMS} are allowed")
    out: dict[str, ParamSpec] = {}
    for name, spec in obj.items():
        where = f"PARAMS[{name!r}]"
        if not isinstance(name, str) or not name.isidentifier():
            errors.append(f"{where}: parameter names must be identifiers such as 'sigma_psf'")
            continue
        if not isinstance(spec, dict):
            errors.append(f"{where} must be a dict with 'min', 'max' (and 'init', 'log')")
            continue
        unknown = sorted(set(spec) - {"init", "min", "max", "log", "per_scan"})
        if unknown:
            errors.append(
                f"{where}: unknown keys {unknown}; use 'init', 'min', 'max', 'log', 'per_scan'"
            )
        if "per_scan" in spec and not isinstance(spec["per_scan"], bool):
            errors.append(f"{where}: 'per_scan' must be True or False")
        lo, hi = spec.get("min"), spec.get("max")
        if lo is None or hi is None:
            errors.append(
                f"{where}: unbounded parameter; give finite 'min' and 'max' (every nuisance "
                "parameter needs a physical bracket)"
            )
            continue
        if not (_is_number(lo) and _is_number(hi)):
            errors.append(f"{where}: 'min' and 'max' must be finite numbers")
            continue
        lo, hi = float(lo), float(hi)
        log = spec.get("log", False)
        if not isinstance(log, bool):
            errors.append(f"{where}: 'log' must be True or False")
            continue
        if not hi > lo:
            errors.append(f"{where}: needs min < max, got min={lo}, max={hi}")
            continue
        if log and lo <= 0:
            errors.append(f"{where}: log=True needs min > 0, got min={lo}")
            continue
        init = spec.get("init")
        if init is None:
            init = math.sqrt(lo * hi) if log else 0.5 * (lo + hi)
        elif not _is_number(init):
            errors.append(f"{where}: 'init' must be a finite number")
            continue
        init = float(init)
        if not lo <= init <= hi:
            errors.append(f"{where}: init={init} lies outside [{lo}, {hi}]")
            continue
        out[name] = ParamSpec(name, init, lo, hi, log, per_scan=bool(spec.get("per_scan", False)))
    return out


_NOISE_HELP = (
    f"NOISE must be one of {NOISE_MODELS}, a positive number (a known σ), "
    '{"kind": "affine", "a": a, "b": b} (σ = a + b·|prediction|) or '
    '{"kind": "poisson_gaussian", "gain": g, "read": r} (σ² = g·max(prediction, 0) + r²)'
)


def _parse_signal_noise(v: dict, errors: list[str]) -> dict[str, Any] | None:
    kind = v.get("kind")
    kind = kind.strip().lower() if isinstance(kind, str) else kind
    if kind not in SIGNAL_NOISE_KEYS:
        errors.append(f"NOISE dict: 'kind' must be one of {tuple(SIGNAL_NOISE_KEYS)}, got {kind!r}")
        return None
    keys = SIGNAL_NOISE_KEYS[kind]
    unknown = sorted(set(map(str, v)) - {"kind", *keys})
    missing = [k for k in keys if k not in v]
    if unknown or missing:
        errors.append(
            f"NOISE {kind!r} takes exactly the keys 'kind', {', '.join(repr(k) for k in keys)}"
            + (f"; unknown {unknown}" if unknown else "")
            + (f"; missing {missing}" if missing else "")
        )
        return None
    vals = {k: v[k] for k in keys}
    bad = [k for k, x in vals.items() if not (_is_number(x) and float(x) >= 0)]
    if bad:
        errors.append(
            f"NOISE {kind!r}: {bad[0]!r} must be a finite number >= 0, got {vals[bad[0]]!r}"
        )
        return None
    if all(float(x) == 0.0 for x in vals.values()):
        errors.append(f"NOISE {kind!r}: the parameters cannot all be zero (σ would vanish)")
        return None
    return {"kind": kind, **{k: float(x) for k, x in vals.items()}}


def parse_noise(v: Any) -> tuple[str | float | dict[str, Any], list[str]]:
    """Normalize a ``NOISE`` value: ``(noise, errors)``.

    Accepts ``"auto" | "gaussian" | "poisson" | "robust"`` (and the aliases ``"huber"``,
    ``"mse"``, ``"l2"``), a positive number (a known σ), or a signal-dependent model as a dict:
    ``{"kind": "affine", "a": a, "b": b}`` (σ = a + b·|y_pred| per entry) or
    ``{"kind": "poisson_gaussian", "gain": g, "read": r}`` (σ² = g·max(y_pred, 0) + r²), with
    finite numbers ``>= 0`` that are not all zero. Tasks use the same rules for the noise model
    they declare (:class:`~nefi.scientist.task.TaskData`).

    Example::

        parse_noise({"kind": "affine", "a": 2.0, "b": 0.01})
        # ({'kind': 'affine', 'a': 2.0, 'b': 0.01}, [])
    """
    errors: list[str] = []
    if isinstance(v, str):
        key = _NOISE_ALIASES.get(v.strip().lower(), v.strip().lower())
        if key in NOISE_MODELS:
            return key, errors
    elif isinstance(v, dict):
        out = _parse_signal_noise(v, errors)
        if out is not None:
            return out, errors
        return "auto", errors
    elif _is_number(v) and float(v) > 0:
        return float(v), errors
    errors.append(f"{_NOISE_HELP}, got {v!r}")
    return "auto", errors


def noise_label(noise: Any) -> str:
    """Short text of a ``NOISE`` value for notebooks and evidence (``"affine (a=2, b=0.01)"``)."""
    if isinstance(noise, Mapping):
        kind = str(noise.get("kind"))
        keys = SIGNAL_NOISE_KEYS.get(kind, ())
        return f"{kind} (" + ", ".join(f"{k}={float(noise[k]):.4g}" for k in keys) + ")"
    return str(noise)


def _parse_noise(v: Any, errors: list[str]) -> str | float | dict[str, Any]:
    noise, errs = parse_noise(v)
    errors.extend(errs)
    return noise


def _parse_budget(v: Any, errors: list[str]) -> str | int | None:
    if v is None:
        return None
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v.strip())
    if isinstance(v, str) and v in BUDGET_NAMES:
        return v
    if isinstance(v, int) and not isinstance(v, bool) and v >= 1:
        return int(v)
    errors.append(f"BUDGET must be one of {BUDGET_NAMES} or a positive step count, got {v!r}")
    return None


def _parse_warm_start(v: Any, errors: list[str]) -> str | None:
    """``"v3"`` for ``"v3"``, ``"3"``, ``"model_v3"``; ``None`` for no warm start."""
    if v is None:
        return None
    if isinstance(v, str):
        m = _MODEL_ID.match(v.strip())
        if m:
            return f"v{int(m.group(1))}"
    errors.append(
        f'WARM_START must be the id of an earlier model that was run, e.g. "v3", got {v!r}'
    )
    return None


def _check_prior(prior: Any, errors: list[str]) -> str:
    if not isinstance(prior, str) or not prior.strip():
        errors.append("PRIOR must be a non-empty nefi prior DSL string, e.g. 'nonnegative + tv'")
        return CONTRACT_DEFAULTS["PRIOR"]
    try:
        from ..priors import combine, parse

        combine(parse(prior))
    except Exception as e:  # noqa: BLE001 - every DSL problem becomes a validation message
        msg = e.args[0] if getattr(e, "args", None) else str(e)
        if "mask" in str(msg):
            msg = f"{msg} (model files cannot pass tensors to priors)"
        errors.append(f"PRIOR {prior!r}: {msg}")
    return prior.strip()


def _contract(tree: ast.Module, errors: list[str]) -> dict[str, Any]:
    """Extract the literal contract constants; reject any other write to them."""
    found: dict[str, ast.AST] = {}
    allowed_targets: set[int] = set()
    for stmt in tree.body:
        targets: list[ast.AST] = []
        value = None
        if isinstance(stmt, ast.Assign):
            targets, value = list(stmt.targets), stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        for t in targets:
            if isinstance(t, ast.Name) and t.id in CONTRACT_NAMES:
                if t.id in found:
                    errors.append(f"line {stmt.lineno}: {t.id} is assigned twice; assign it once")
                found[t.id] = value  # type: ignore[assignment]
                allowed_targets.add(id(t))
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in CONTRACT_NAMES:
            if isinstance(node.ctx, ast.Store | ast.Del) and id(node) not in allowed_targets:
                errors.append(
                    f"line {node.lineno}: {node.id} may only be assigned once, at top level"
                )
        elif isinstance(node, ast.Attribute | ast.Subscript) and isinstance(
            node.ctx, ast.Store | ast.Del
        ):
            if _root_name(node) in CONTRACT_NAMES:
                errors.append(
                    f"line {node.lineno}: {_root_name(node)} must stay a literal constant; do not "
                    "modify it"
                )
        elif isinstance(node, ast.Global | ast.Nonlocal):
            bad = [n for n in node.names if n in CONTRACT_NAMES]
            if bad:
                errors.append(f"line {node.lineno}: {bad[0]} cannot be declared global")
    values = dict(CONTRACT_DEFAULTS)
    for name, node in found.items():
        v = _literal(node, name, errors)
        if v is not None:
            values[name] = v
    return values


def _forward_def(tree: ast.Module, errors: list[str], warnings: list[str]) -> None:
    fwd = [s for s in tree.body if isinstance(s, ast.FunctionDef) and s.name == "forward"]
    if not fwd:
        errors.append("define 'def forward(x, p):' at top level (it returns the predicted data)")
        return
    if len(fwd) > 1:
        errors.append("'forward' is defined more than once")
    f = fwd[-1]
    a = f.args
    pos = list(a.posonlyargs) + list(a.args)
    n_required = len(pos) - len(a.defaults)
    if len(pos) < 2 or n_required != 2 or a.vararg or a.kwarg or a.kwonlyargs:
        errors.append(
            f"line {f.lineno}: forward must have the signature forward(x, p) (extra arguments "
            "need defaults; no *args/**kwargs)"
        )
    if not any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(f)):
        warnings.append("forward has no 'return <prediction>' statement")


def check_source(source: str, *, model_id: str | None = None) -> tuple[ModelSpec | None, list[str]]:
    """Validate without raising: ``(spec, [])`` for a valid file, ``(None, errors)`` otherwise.

    Example::

        spec, errors = check_source(EXAMPLE_SOURCE)
        assert errors == [] and spec.n_params == 2
    """
    if not isinstance(source, str):
        return None, ["the model source must be a string"]
    if len(source.encode()) > MAX_SOURCE_BYTES:
        return None, [f"the model file is larger than {MAX_SOURCE_BYTES // 1000} kB"]
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return None, [f"line {e.lineno}: syntax error: {e.msg}"]
    errors: list[str] = []
    warnings: list[str] = []
    checker = _SafetyChecker(_import_bound_names(tree))
    checker.visit(tree)
    errors.extend(checker.errors)
    values = _contract(tree, errors)
    params = _parse_params(values["PARAMS"], errors)
    noise = _parse_noise(values["NOISE"], errors)
    budget = _parse_budget(values["BUDGET"], errors)
    warm = _parse_warm_start(values["WARM_START"], errors)
    rep = values["REPRESENTATION"]
    if not isinstance(rep, str) or rep.strip().lower() not in REPRESENTATIONS:
        errors.append(f"REPRESENTATION must be one of {REPRESENTATIONS}, got {rep!r}")
        rep = CONTRACT_DEFAULTS["REPRESENTATION"]
    rep = rep.strip().lower()
    prior = _check_prior(values["PRIOR"], errors)
    _forward_def(tree, errors, warnings)
    doc = ast.get_docstring(tree) or ""
    if not doc.strip():
        warnings.append("add a module docstring that states the hypothesis in words")
    if params:
        # each name appears once as a PARAMS key; a second occurrence is the read p["name"]
        counts: dict[str, int] = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in params:
                counts[n.value] = counts.get(n.value, 0) + 1
        for k in params:
            if counts.get(k, 0) <= 1:
                warnings.append(f"parameter {k!r} is never read in the code (p[{k!r}])")
    if errors:
        return None, errors
    spec = ModelSpec(
        source=source,
        hypothesis=doc.strip(),
        params=params,
        prior=prior,
        noise=noise,
        representation=rep,
        budget=budget,
        model_id=model_id,
        warnings=warnings,
        warm_start=warm,
    )
    if model_id is not None and warm == model_id:
        return None, [f"WARM_START names the model itself ({model_id}); name an earlier model"]
    return spec, []


def validate(source: str, *, model_id: str | None = None) -> ModelSpec:
    """Check a model file against the contract without executing it.

    Raises:
        ModelValidationError: listing every problem found (with line numbers).

    Example::

        spec = validate(EXAMPLE_SOURCE, model_id="v1")
        spec.params["sigma_psf"].max          # 6.0
    """
    spec, errors = check_source(source, model_id=model_id)
    if errors:
        raise ModelValidationError(errors)
    assert spec is not None
    return spec


# =============================================================================================
# execution (sandbox only)
# =============================================================================================
def _guarded_import(
    name: str,
    globals: Mapping[str, Any] | None = None,  # noqa: A002 - signature of __import__
    locals: Mapping[str, Any] | None = None,  # noqa: A002
    fromlist: tuple[str, ...] | list[str] | None = (),
    level: int = 0,
) -> types.ModuleType:
    if level:
        raise ImportError("relative imports are not allowed in model files")
    blocks = name == MECHANISMS_MODULE or (
        name == _MECHANISMS_PARENT and bool(fromlist) and set(fromlist) == {_MECHANISMS_NAME}
    )
    if blocks:  # the building blocks of nefi.scientist.mechanisms
        for f in fromlist or ():
            if f == "*" or f.startswith("_"):
                raise ImportError(f"importing {f!r} from {name!r} is not allowed in model files")
        return _builtins.__import__(name, globals, locals, fromlist or (), 0)
    parts = name.split(".")
    if parts[0] not in ALLOWED_IMPORTS + _ALSO_ALLOWED or any(
        p in FORBIDDEN_ATTRS or p.startswith("_") for p in parts[1:]
    ):
        raise ImportError(f"import of {name!r} is not allowed in model files")
    for f in fromlist or ():
        if f == "*" or f in FORBIDDEN_ATTRS or (f.startswith("_") and parts[0] != "__future__"):
            raise ImportError(f"importing {f!r} from {name!r} is not allowed in model files")
    return _builtins.__import__(name, globals, locals, fromlist or (), 0)


def safe_builtins() -> dict[str, Any]:
    """The builtins visible to a model file: :data:`SAFE_BUILTINS` plus a guarded import."""
    out = {n: getattr(_builtins, n) for n in SAFE_BUILTINS if hasattr(_builtins, n)}
    out["__import__"] = _guarded_import
    return out


def load_module(source: str, *, filename: str = "model.py", check: bool = True) -> types.ModuleType:
    """Execute a model file in a fresh module with restricted builtins and an import guard.

    Only the sandboxed runner calls this; the agent's code never runs in the calling process of
    a session. Tracebacks show the file's own lines (registered under ``filename``).

    Example::

        mod = load_module(EXAMPLE_SOURCE, filename="model_v1.py")    # in the sandbox
        y = mod.forward(torch.rand(16, 16), {"sigma_psf": torch.tensor(1.0),
                                             "offset": torch.tensor(0.0)})
    """
    if check:
        validate(source)
    code = compile(source, filename, "exec", dont_inherit=True)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    mod = types.ModuleType(filename.rsplit("/", 1)[-1].removesuffix(".py"))
    mod.__dict__["__builtins__"] = safe_builtins()
    exec(code, mod.__dict__)  # noqa: S102 - validated source, restricted builtins, sandbox only
    return mod


class NuisanceForward(nn.Module):
    """``forward(x, p)`` with its bounded nuisance parameters as trainable raw values.

    ``p[name]`` is a 0-d tensor in natural units, ``min + (max − min)·σ(h)`` (log space when
    ``log``), so gradient steps on the raw value ``h`` never leave the box. Wrap it in
    ``FunctionOperator(module, trainable=True)`` to estimate the parameters jointly with the
    field.

    Example::

        mod = NuisanceForward(lambda x, p: p["gain"] * x,
                              {"gain": ParamSpec("gain", 1.0, 0.5, 2.0)})
        y = mod(torch.ones(4))
        mod.estimates()             # {'gain': 1.0}
    """

    def __init__(
        self,
        fn: Callable[[torch.Tensor, dict[str, torch.Tensor]], torch.Tensor],
        params: Mapping[str, ParamSpec],
    ) -> None:
        super().__init__()
        self.fn = fn
        self.specs: dict[str, ParamSpec] = dict(params)
        self.raw = nn.ParameterDict(
            {
                k: nn.Parameter(torch.tensor(s.to_raw(), dtype=torch.float32))
                for k, s in self.specs.items()
            }
        )
        self.__name__ = "forward"

    def values(self, overrides: Mapping[str, float] | None = None) -> dict[str, torch.Tensor]:
        """Natural values (0-d tensors); ``overrides`` replaces some by fixed numbers."""
        out = {}
        for k, s in self.specs.items():
            raw = self.raw[k]
            if overrides is not None and k in overrides:
                out[k] = torch.as_tensor(float(overrides[k]), dtype=raw.dtype, device=raw.device)
            else:
                out[k] = s.natural(raw)
        return out

    def estimates(self) -> dict[str, float]:
        """Current natural values as floats."""
        with torch.no_grad():
            return {k: float(v) for k, v in self.values().items()}

    def at_bounds(self, tol: float = AT_BOUND_TOL) -> dict[str, str]:
        """``{name: "min" | "max"}`` for parameters within ``tol`` (5 % of the box by default, in
        the transformed coordinate) of an edge of their box."""
        est = self.estimates()
        out = {}
        for k, s in self.specs.items():
            b = s.at_bound(est[k], tol)
            if b:
                out[k] = b
        return out

    def forward(
        self, x: torch.Tensor, overrides: Mapping[str, float] | None = None
    ) -> torch.Tensor:
        return self.fn(x, self.values(overrides))


__all__ = [
    "ALLOWED_IMPORTS",
    "AT_BOUND_TOL",
    "CONTRACT_DEFAULTS",
    "DESIGN_EXAMPLE",
    "EXAMPLE_SOURCE",
    "MAX_PARAMS",
    "MECHANISMS_MODULE",
    "NOISE_MODELS",
    "REPRESENTATIONS",
    "SIGNAL_NOISE_KEYS",
    "ModelSpec",
    "ModelValidationError",
    "NuisanceForward",
    "ParamSpec",
    "check_source",
    "load_module",
    "noise_label",
    "parse_noise",
    "safe_builtins",
    "validate",
]
