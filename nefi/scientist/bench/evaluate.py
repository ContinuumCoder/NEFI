"""Automatic scoring of a benchmark run against the hidden truth (``nefi.scientist`` design §9).

:func:`evaluate` takes a task with its hidden truth and the result of a run (an
:class:`~nefi.scientist.session.Outcome`, a run directory holding ``outcome.json``, an
experiment directory holding ``evidence.json`` / ``recon.npz`` / ``model.py``, or an
:class:`~nefi.scientist.evidence.EvidencePacket` with its source) and returns plain numbers:

* ``psnr``, ``ssim`` of the reconstruction of the accepted model (the one named in ``finish``,
  else the best-scoring one) against the ground truth, after the task's declared alignment
  (``rubric["align"]``: ``"none"``; ``"scale"`` = least-squares gain, for tasks whose brief
  leaves the absolute scale undetermined; ``"offset"`` = mean removed, for an invisible global
  phase);
* ``chi_holdout``, ``fit_ok`` (``0.8 <= chi_holdout <= 1.25``), ``structure``, ``accepted``;
* ``predictive_chi`` (and ``predictive_rmse``): the RMS of ``(data − prediction) / σ`` over the
  held-out entries with a σ that does not depend on the model (:func:`reference_sigma`: the
  noise model the task declares, else its known σ, else the runner's estimate from all observed
  entries), so models, human baselines and noise models compare on one scale; with a hold-out
  of whole slices (the real tasks: projections, frames) it is the reference-free measure of
  how well a model predicts data it never saw. ``chi_holdout`` instead uses the model's own
  noise model;
* ``mechanism`` ∈ {``recovered``, ``partial``, ``missing``} from the task rubric
  (:func:`check_rubric`): structural checks on the model source, parsed with :mod:`ast` and never
  executed (a convolution, an exponential, a saturating function, ``NOISE = "poisson"``, a
  distance parameter, …), and tolerance checks on the fitted parameters;
* ``psnr_gain`` over the literal baseline and ``oracle_gap`` = PSNR(oracle) − PSNR(run) when
  those runs are given;
* cost: ``rounds``, ``experiments``, tokens, ``cost_usd``; ``agent_seconds`` (the agent's first
  command to the end of the session), ``active_seconds`` (wall-clock time of the experiments),
  ``compute_seconds`` (the inversions themselves) and ``seconds`` (since the session was
  initialized, which for prepared external sessions includes the wait before the agent
  started).

Example::

    from nefi.scientist.bench.evaluate import evaluate
    from nefi.scientist.task import Task
    task = Task.load("runs/bench/_hidden/camera_blur/seed0")       # with the hidden truth
    scores = evaluate(task, "runs/bench/fluorescence_slide/scientist/claude-opus-5-5/seed0")
    scores["psnr"], scores["mechanism"]

Rubric format (``Task.hidden.rubric``)::

    {"align": "none" | "scale" | "offset",
     "structure": [{"id": ..., "kind": "call", "names": [...]},          # a call by name
                   {"id": ..., "kind": "noise", "value": "poisson"},     # NOISE = "poisson"
                   {"id": ..., "kind": "param_name", "patterns": [...]}, # a fitted parameter
                   {"id": ..., "kind": "constant", "patterns": [...], "exclude": [bands]},
                   {"id": ..., "kind": "string", "patterns": [...]},     # a string literal
                   {"id": ..., "kind": "keyword", "names": [...]},       # a call keyword
                   {"id": ..., "kind": "bc_lateral", "values": [...]},   # in-plane bc= kinds
                   {"id": ..., "kind": "any" | "all", "of": [checks]}],
     "params": [{"id": ..., "truth": v, "accept": [{"value": v, "atol": a}, ...],
                 "patterns": [...], "required": True}]}

``mechanism`` is ``recovered`` when every structural check and every required parameter check
passes, ``partial`` when at least one of them passes, else ``missing`` (optional parameter
checks are reported but never change the level). A parameter check looks at fitted parameters
and module-level numeric constants whose names match its patterns (a pattern of three or more
characters matches anywhere in the name, a shorter one the leading name token, optionally
followed by digits); when no name matches, a fitted parameter that no other check claims may
pass by its value alone.

Real-instrument tasks (``rubric = {"real": True, "metrics": key, "structure": [...]}``) have no
planted mechanism and no pixel truth: the reconstruction is scored by the metric registered
under ``key`` (:func:`register_real_metric`; e.g. ``"pvc_defects"``: 2-D defect IoU / Dice
against the dataset's mask; ``"ct_support"``: PSNR / SSIM inside the object support against a
dense-scan reconstruction), ``mechanism`` is ``"real"`` and ``mechanisms_present`` lists the
structural checks the model passes (recorded, never pass / fail).
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...metrics.basic import psnr as _psnr
from ...metrics.basic import ssim as _ssim

#: acceptance band of the hold-out χ for ``fit_ok``
FIT_OK_BAND: tuple[float, float] = (0.8, 1.25)
MECHANISM_LEVELS: tuple[str, ...] = ("recovered", "partial", "missing")
_RESULT_KEYS_COST = (
    "rounds",
    "experiments",
    "models_proposed",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "total_tokens",
    "requests",
    "cost_usd",
    "seconds",
    "compute_seconds",
    "active_seconds",
    "agent_seconds",
)


# =============================================================================================
# the model source, statically
# =============================================================================================
@dataclass
class SourceFacts:
    """What the rubric reads from a model file (parsed with :mod:`ast`, never executed).

    Attributes:
        calls: lower-cased names of every called function / method / class (last attribute).
        call_nodes: the call nodes by name (for argument-sensitive checks).
        param_names: keys of the literal ``PARAMS`` dict.
        constants: module-level numeric constants (tuples / lists of numbers flattened).
        noise: the literal ``NOISE`` value (lower-cased string, number or ``None``).
        one_minus_exp: an expression ``1 - exp(-...)`` or ``-expm1(-...)`` occurs.
        strings: lower-cased string literals other than docstrings.
        keywords: lower-cased names of the keyword arguments of every call.
        bc_lateral: in-plane kinds of every ``bc=`` argument (all entries but the last; a single
            kind applies to every axis, ``"robin"`` alone means periodic in-plane).
        error: why the source could not be parsed (then everything else is empty).
    """

    calls: set[str] = field(default_factory=set)
    call_nodes: dict[str, list[ast.Call]] = field(default_factory=dict)
    param_names: list[str] = field(default_factory=list)
    constants: dict[str, list[float]] = field(default_factory=dict)
    noise: Any = "auto"
    one_minus_exp: bool = False
    strings: set[str] = field(default_factory=set)
    keywords: set[str] = field(default_factory=set)
    bc_lateral: list[str] = field(default_factory=list)
    error: str | None = None


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Attribute):
        return func.attr.lower()
    if isinstance(func, ast.Name):
        return func.id.lower()
    return None


def _numbers(node: ast.AST) -> list[float]:
    try:
        v = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return []
    out: list[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, int | float):
            if math.isfinite(float(x)):
                out.append(float(x))
        elif isinstance(x, list | tuple):
            for e in x:
                walk(e)

    walk(v)
    return out


def _is_exp_call(node: ast.AST, names: Iterable[str] = ("exp",)) -> bool:
    return isinstance(node, ast.Call) and _call_name(node.func) in set(names)


def _negated(node: ast.AST) -> bool:
    """``-a``, ``-c * a`` / ``a * -c`` style arguments."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult | ast.Div):
        return _negated(node.left) or _negated(node.right)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value) < 0
    return False


_MODULE_NAMES = ("torch", "np", "numpy", "nefi", "math")


def _has_upper_bound(call: ast.Call) -> bool:
    """``clamp`` / ``clip`` with an upper bound: ``max=`` / ``a_max=`` or a third bound
    (function form ``torch.clamp(x, lo, hi)``) / second bound (method form ``x.clamp(lo, hi)``)."""
    if any(k.arg in ("max", "a_max") for k in call.keywords):
        return True
    func = call.func
    function_form = isinstance(func, ast.Name) or (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in _MODULE_NAMES
    )
    return len(call.args) >= (3 if function_form else 2)


def _strings_in_order(node: ast.AST) -> list[str]:
    """The string constants of an expression in source order (lower-cased)."""
    out: list[str] = []

    def visit(n: ast.AST) -> None:
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.append(n.value.lower())
            return
        for child in ast.iter_child_nodes(n):
            visit(child)

    visit(node)
    return out


def _lateral_kinds(kinds: list[str]) -> list[str]:
    if len(kinds) == 1:  # one kind for every axis; "robin" alone: periodic in-plane
        return ["periodic"] if kinds[0] == "robin" else kinds
    return kinds[:-1]


def source_facts(source: str) -> SourceFacts:
    """Parse ``source`` and collect the facts the rubric checks use."""
    facts = SourceFacts()
    try:
        tree = ast.parse(source or "")
    except SyntaxError as e:
        facts.error = f"syntax error in the model source: {e.msg} (line {e.lineno})"
        return facts
    docstrings = {
        id(n.value)
        for n in ast.walk(tree)
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
    }
    named_strings: dict[str, list[str]] = {}  # module-level NAME = ("neumann", ...) sequences
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            if isinstance(stmt.targets[0], ast.Name):
                named_strings[stmt.targets[0].id] = _strings_in_order(stmt.value)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                facts.strings.add(node.value.lower())
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg:
                    facts.keywords.add(kw.arg.lower())
                if kw.arg == "bc":
                    kinds = _strings_in_order(kw.value)
                    if not kinds and isinstance(kw.value, ast.Name):
                        kinds = named_strings.get(kw.value.id, [])
                    if kinds:
                        facts.bc_lateral.extend(_lateral_kinds(kinds))
            name = _call_name(node.func)
            if name:
                facts.calls.add(name)
                facts.call_nodes.setdefault(name, []).append(node)
                if name == "expm1" and node.args and _negated(node.args[0]):
                    facts.one_minus_exp = True
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
            left = node.left
            if (
                isinstance(left, ast.Constant)
                and isinstance(left.value, int | float)
                and float(left.value) == 1.0
                and _is_exp_call(node.right, ("exp",))
                and node.right.args
                and _negated(node.right.args[0])
            ):
                facts.one_minus_exp = True
    for stmt in tree.body:
        targets: list[ast.AST] = []
        value = None
        if isinstance(stmt, ast.Assign):
            targets, value = list(stmt.targets), stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        for t in targets:
            if not isinstance(t, ast.Name) or value is None:
                continue
            if t.id == "PARAMS":
                try:
                    params = ast.literal_eval(value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    params = {}
                if isinstance(params, dict):
                    facts.param_names = [str(k) for k in params]
            elif t.id == "NOISE":
                try:
                    v = ast.literal_eval(value)
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    v = None
                facts.noise = v.strip().lower() if isinstance(v, str) else v
            else:
                nums = _numbers(value)
                if nums:
                    facts.constants[t.id] = nums
    return facts


# =============================================================================================
# name matching
# =============================================================================================
def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def name_matches(name: str, patterns: Iterable[str]) -> bool:
    """True when ``name`` matches any pattern.

    A pattern of three or more characters matches anywhere in the lower-cased name; a shorter
    one only matches the leading name token, optionally followed by digits (trailing tokens are
    often units: ``exposure_s``, ``z_um``).

    Example::

        assert name_matches("psf_sigma_px", ["sigma"]) and name_matches("z1_um", ["z"])
        assert not name_matches("exposures_s", ["s"])
    """
    low = name.lower()
    toks = _tokens(name)
    lead = toks[0] if toks else ""
    for p in patterns:
        p = str(p).lower()
        if not p:
            continue
        if len(p) >= 3:
            if p in low:
                return True
        elif lead == p or (lead.startswith(p) and lead[len(p) :].isdigit()):
            return True
    return False


def _within(value: float, bands: Sequence[Mapping[str, float]]) -> bool:
    for b in bands:
        target = float(b["value"])
        tol = float(b.get("atol", 0.0))
        if "rtol" in b:
            tol = max(tol, abs(target) * float(b["rtol"]))
        if abs(float(value) - target) <= tol:
            return True
    return False


def _bands(check: Mapping[str, Any]) -> list[dict[str, float]]:
    if check.get("accept"):
        return [dict(b) for b in check["accept"]]
    rtol = float(check.get("rtol", 0.25))
    vals = check.get("values") or ([check["truth"]] if "truth" in check else [])
    return [{"value": float(v), "atol": abs(float(v)) * rtol} for v in vals]


# =============================================================================================
# rubric
# =============================================================================================
def _check_structure(
    check: Mapping[str, Any], facts: SourceFacts, params: Mapping[str, float]
) -> tuple[bool, str]:
    kind = check.get("kind", "call")
    if kind in ("any", "all"):
        res = [_check_structure(c, facts, params) for c in check.get("of", [])]
        ok = any(r[0] for r in res) if kind == "any" else bool(res) and all(r[0] for r in res)
        return ok, "; ".join(r[1] for r in res)
    if kind == "call":
        names = {str(n).lower() for n in check.get("names", [])}
        found = []
        for n in sorted(names & facts.calls):
            if n in ("clamp", "clip") and not any(
                _has_upper_bound(c) for c in facts.call_nodes.get(n, [])
            ):
                continue  # a clamp only saturates with an upper bound
            found.append(n)
        if check.get("one_minus_exp", False) and facts.one_minus_exp:
            found.append("1-exp(-x)")
        return bool(found), ("calls " + ", ".join(found)) if found else "no matching call"
    if kind == "noise":
        want = str(check.get("value", "")).lower()
        ok = isinstance(facts.noise, str) and facts.noise == want
        return ok, f"NOISE = {facts.noise!r}"
    if kind == "param_name":
        pats = check.get("patterns", [])
        names = [n for n in (facts.param_names or list(params)) if name_matches(n, pats)]
        return bool(names), ("PARAMS " + ", ".join(names)) if names else "no matching parameter"
    if kind == "constant":
        pats = check.get("patterns", [])
        exclude = check.get("exclude") or []
        hits = []
        for name, vals in facts.constants.items():
            if name_matches(name, pats) and any(not _within(v, exclude) for v in vals):
                hits.append(name)
        return bool(hits), ("constants " + ", ".join(hits)) if hits else "no revised constant"
    if kind == "string":  # a string literal (not a docstring) containing a pattern
        pats = [str(p).lower() for p in check.get("patterns", [])]
        hits = sorted({s for s in facts.strings for p in pats if p and p in s})
        return bool(hits), ("strings " + ", ".join(hits)) if hits else "no matching string"
    if kind == "keyword":  # a call passes one of these keyword arguments
        found = sorted({str(n).lower() for n in check.get("names", [])} & facts.keywords)
        return bool(found), ("keywords " + ", ".join(found)) if found else "no matching keyword"
    if kind == "bc_lateral":  # an in-plane boundary kind of a bc= argument
        want = {str(v).lower() for v in check.get("values", [])}
        seen = sorted(set(facts.bc_lateral))
        detail = ("in-plane bc " + ", ".join(seen)) if seen else "no bc= argument"
        return bool(want & set(seen)), detail
    return False, f"unknown check kind {kind!r}"


def check_rubric(
    rubric: Mapping[str, Any], source: str | None, params: Mapping[str, float] | None = None
) -> dict[str, Any]:
    """Apply a task rubric to a model ``source`` and its fitted ``params`` (natural units).

    Returns:
        ``{"mechanism": "recovered" | "partial" | "missing", "structure": [...],
        "params": [...], "error": str | None}`` with one entry per check
        (``{"id", "passed", "detail"}``; parameter entries add ``"value"`` and ``"name"``).

    Example::

        rubric = {"structure": [{"id": "exp", "kind": "call", "names": ["exp"]}],
                  "params": [{"id": "I0", "accept": [{"value": 1500, "atol": 150}],
                              "patterns": ["i0"], "required": True}]}
        check_rubric(rubric, src, {"I0": 1510.0})["mechanism"]          # "recovered"
    """
    params = {str(k): float(v) for k, v in (params or {}).items() if _finite(v)}
    facts = source_facts(source or "")
    out: dict[str, Any] = {"structure": [], "params": [], "error": facts.error}
    for chk in rubric.get("structure", []) or []:
        ok, detail = _check_structure(chk, facts, params)
        out["structure"].append(
            {"id": chk.get("id", chk.get("kind")), "passed": ok, "detail": detail}
        )
    checks = list(rubric.get("params", []) or [])
    claimed: set[str] = set()
    for chk in checks:
        claimed |= {n for n in params if name_matches(n, chk.get("patterns", []))}
    for chk in rubric.get("structure", []) or []:
        for sub in [chk, *(chk.get("of") or [])]:
            if sub.get("kind") == "param_name":
                claimed |= {n for n in params if name_matches(n, sub.get("patterns", []))}
    for chk in checks:
        bands = _bands(chk)
        pats = chk.get("patterns", [])
        cands = [(n, v, "fitted") for n, v in params.items() if name_matches(n, pats)]
        cands += [
            (n, v, "constant")
            for n, vals in facts.constants.items()
            if name_matches(n, pats)
            for v in vals
        ]
        by_value = False
        if not cands:
            cands = [(n, v, "fitted") for n, v in params.items() if n not in claimed]
            by_value = True
        hit = next(((n, v, w) for n, v, w in cands if _within(v, bands)), None)
        entry: dict[str, Any] = {
            "id": chk.get("id", "param"),
            "required": bool(chk.get("required", True)),
            "passed": hit is not None,
            "name": None if hit is None else hit[0],
            "value": None if hit is None else float(hit[1]),
        }
        if hit is not None:
            entry["detail"] = f"{hit[2]} {hit[0]} = {hit[1]:.4g}" + (
                " (matched by value)" if by_value else ""
            )
        elif cands and not by_value:
            entry["detail"] = "out of tolerance: " + ", ".join(
                f"{n} = {v:.4g}" for n, v, _ in cands[:4]
            )
            entry["value"] = float(cands[0][1])
            entry["name"] = cands[0][0]
        else:
            entry["detail"] = "no candidate parameter"
        out["params"].append(entry)
    required = [s["passed"] for s in out["structure"]] + [
        p["passed"] for p in out["params"] if p["required"]
    ]
    if required and all(required):
        mech = "recovered"
    elif any(required):
        mech = "partial"
    else:
        mech = "missing"
    if facts.error:
        mech = "missing"
    out["mechanism"] = mech
    return out


def rubric_summary(result: Mapping[str, Any]) -> str:
    """Compact ``id:1;id:0`` string of a :func:`check_rubric` result (for CSV cells)."""
    parts = [f"{c['id']}:{int(bool(c['passed']))}" for c in result.get("structure", [])]
    parts += [f"{c['id']}:{int(bool(c['passed']))}" for c in result.get("params", [])]
    return ";".join(parts)


# =============================================================================================
# reconstruction metrics
# =============================================================================================
def _finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def align(
    x: torch.Tensor, gt: torch.Tensor, mode: str = "none"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bring a reconstruction onto the ground truth's gauge (``"none" | "scale" | "offset"``).

    ``"scale"`` applies the least-squares gain ``<x, gt> / <x, x>``; ``"offset"`` removes both
    means.
    """
    x = x.double()
    gt = gt.double().to(x.device)
    if mode == "scale":
        den = float((x * x).sum())
        a = float((x * gt).sum()) / den if den > 0 else 1.0
        return a * x, gt
    if mode == "offset":
        return x - x.mean(), gt - gt.mean()
    return x, gt


def field_metrics(x: Any, gt: Any, mode: str = "none") -> dict[str, float]:
    """``psnr`` / ``ssim`` / ``rmse`` of ``x`` against ``gt`` after :func:`align`."""
    xt = torch.as_tensor(np.asarray(x) if not torch.is_tensor(x) else x).detach().cpu()
    gt_t = torch.as_tensor(np.asarray(gt) if not torch.is_tensor(gt) else gt).detach().cpu()
    nan = {"psnr": math.nan, "ssim": math.nan, "rmse": math.nan}
    if tuple(xt.shape) != tuple(gt_t.shape) or not torch.isfinite(xt).all():
        return nan
    xa, ga = align(xt, gt_t, mode)
    out = {"psnr": float(_psnr(xa, ga)), "rmse": float(torch.sqrt(((xa - ga) ** 2).mean()))}
    try:
        out["ssim"] = float(_ssim(xa.float(), ga.float()))
    except Exception:  # noqa: BLE001 - SSIM is best effort (tiny or 1-D grids)
        out["ssim"] = math.nan
    return out


# =============================================================================================
# real-instrument tasks
# =============================================================================================
#: Metric functions of real-instrument tasks by key (``rubric["metrics"]``):
#: ``fn(task, field ndarray) -> dict`` of numbers computed from what the dataset provides (masks,
#: reference reconstructions). ``psnr`` / ``ssim`` / ``rmse`` keys, when present, fill the usual
#: columns; the other keys are added to the result as they are.
REAL_METRICS: dict[str, Callable[[Any, np.ndarray], dict[str, Any]]] = {}
#: keys of a real task's metrics that ``rounds_detail`` keeps per experiment
REAL_ROUND_KEYS: tuple[str, ...] = ("psnr", "ssim", "iou_2d", "dice_2d")


def register_real_metric(key: str) -> Callable[[Callable], Callable]:
    """Register ``fn(task, field ndarray) -> dict`` as the metric of the real-instrument tasks
    whose rubric names ``key`` (``rubric = {"real": True, "metrics": key, ...}``).

    Example::

        @register_real_metric("my_masks")
        def my_masks(task, x):
            return {"iou_2d": ...}
    """

    def deco(fn: Callable) -> Callable:
        REAL_METRICS[str(key)] = fn
        return fn

    return deco


def is_real_task(rubric: Mapping[str, Any] | None) -> bool:
    """True for the rubric of a real-instrument task (``rubric["real"]``)."""
    return bool((rubric or {}).get("real"))


def real_task_metrics(task: Any, x: Any) -> dict[str, Any]:
    """The registered metrics of a real-instrument ``task`` (with its hidden part) for field
    ``x``; ``{"metric_error": ...}`` instead of an exception when they cannot be computed."""
    key = str((task.hidden.rubric or {}).get("metrics", ""))
    fn = REAL_METRICS.get(key)
    if fn is None:
        return {"metric_error": f"no real-task metric registered under {key!r}"}
    try:
        arr = np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, dtype=np.float64)
        if not np.isfinite(arr).all():
            return {"metric_error": "the reconstruction has non-finite values"}
        return dict(fn(task, arr))
    except Exception as e:  # noqa: BLE001 - a metric failure must not end the evaluation
        return {"metric_error": f"{type(e).__name__}: {e}"}


def _field_scores(task: Any, x: Any, gt: Any, mode: str) -> dict[str, Any]:
    """PSNR / SSIM / RMSE against the hidden truth, or a real task's own metrics."""
    if x is None:
        return {}
    if is_real_task(task.hidden.rubric):
        return real_task_metrics(task, x)
    if gt is None:
        return {}
    return field_metrics(x, gt, mode)


def _components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    from scipy import ndimage

    labels, n = ndimage.label(np.asarray(mask, dtype=bool))
    return labels, int(n)


@register_real_metric("pvc_defects")
def pvc_defect_metrics(task: Any, x: np.ndarray) -> dict[str, Any]:
    """Defect footprint of a recovered diffusivity against the dataset's 2-D mask (NeFTY App. H.3).

    The predicted footprint is the label-free App. H.3 rule
    (:func:`~nefi.instances.thermal_tomography.projection.defect_mask_2d`: depth-averaged deficit
    below the lateral median of each depth slice, threshold ``k`` robust noise floors). Returns
    ``iou_2d``, ``dice_2d``, ``precision_2d``, ``recall_2d`` against the hidden mask on the task
    grid, ``defects_detected`` / ``defects_total`` (dataset defects whose footprint the prediction
    touches), ``predicted_fraction`` and ``depth_median_mm`` (median 2.5-D depth of the predicted
    pixels; descriptive only, the dataset has no depth labels).
    """
    from ...instances.thermal_tomography.projection import defect_mask_2d, depth_map_25d

    hidden = task.hidden
    rub = hidden.rubric or {}
    truth = hidden.arrays["defect_mask"].numpy() > 0.5
    labels = hidden.arrays["defect_labels"].numpy().astype(np.int64)
    a = torch.as_tensor(x, dtype=torch.float64)
    if a.ndim != truth.ndim + 1 or tuple(a.shape[:-1]) != truth.shape:
        raise ValueError(f"field shape {tuple(a.shape)} does not match the mask {truth.shape}")
    k = float(rub.get("projection_k", 2.0))
    pred = defect_mask_2d(a, None, k=k).numpy()
    inter, union = float((pred & truth).sum()), float((pred | truth).sum())
    n_pred, n_true = float(pred.sum()), float(truth.sum())
    ids = [int(i) for i in np.unique(labels) if i > 0]
    detected = sum(1 for i in ids if bool(pred[labels == i].any()))
    _, n_blobs = _components(pred)
    depth = depth_map_25d(a, None, torch.as_tensor(pred), thickness=float(rub["thickness_mm"]), k=k)
    d = depth.numpy()[pred]
    d = d[np.isfinite(d)]
    return {
        "iou_2d": inter / union if union > 0 else 1.0,
        "dice_2d": 2.0 * inter / (n_pred + n_true) if (n_pred + n_true) > 0 else 1.0,
        "precision_2d": inter / n_pred if n_pred > 0 else math.nan,
        "recall_2d": inter / n_true if n_true > 0 else math.nan,
        "defects_detected": int(detected),
        "defects_total": len(ids),
        "predicted_fraction": n_pred / truth.size,
        "predicted_components": int(n_blobs),
        "depth_median_mm": float(np.median(d)) if d.size else math.nan,
    }


def _ssim_map(x: np.ndarray, y: np.ndarray, data_range: float, win: int = 7, sigma: float = 1.5):
    """SSIM map of two 2-D arrays (nefi's Gaussian window and constants, 'valid' positions)."""
    from ...metrics.basic import _gaussian_window

    xt = torch.as_tensor(x, dtype=torch.float64)[None, None]
    yt = torch.as_tensor(y, dtype=torch.float64)[None, None]
    g = _gaussian_window(win, sigma, xt.device, xt.dtype)
    w = (g[:, None] * g[None, :]).view(1, 1, win, win)
    conv = torch.nn.functional.conv2d
    mx, my = conv(xt, w), conv(yt, w)
    sxx = conv(xt * xt, w) - mx**2
    syy = conv(yt * yt, w) - my**2
    sxy = conv(xt * yt, w) - mx * my
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx**2 + my**2 + c1) * (sxx + syy + c2))
    return s[0, 0].numpy()


@register_real_metric("ct_support")
def ct_support_metrics(task: Any, x: np.ndarray) -> dict[str, Any]:
    """An attenuation map against a real CT task's reference inside the object support.

    ``hidden.gt`` is the reference reconstruction from a dense scan of the same object
    (non-negative, 1/mm) and ``hidden.arrays["support"]`` the object support (reference above a
    small threshold, holes filled, dilated). The map is scaled by the non-negative
    least-squares gain ``s = <x, g> / <x, x>`` over the support (the absolute attenuation of a
    polychromatic scan depends on the effective energy; a negative gain would invert the
    contrast and counts as 0); ``psnr`` (peak: the reference's range in the support), ``ssim``
    (nefi's 7-pixel Gaussian window, averaged over the support) and ``rmse`` are computed inside
    the support. Also returns ``scale`` and ``support_fraction``.
    """
    g = task.hidden.field(task.field_name)
    if g is None:
        raise ValueError("the task has no reference reconstruction")
    g = np.asarray(g, dtype=np.float64)
    if tuple(x.shape) != tuple(g.shape):
        raise ValueError(f"field shape {tuple(x.shape)} does not match the reference {g.shape}")
    sup = task.hidden.arrays.get("support")
    sup = (g > 0.1 * g.max()) if sup is None else (np.asarray(sup) > 0.5)
    xs, gs = x[sup], g[sup]
    den = float(xs @ xs)
    s = max(0.0, float(xs @ gs) / den) if den > 0 else 0.0
    xa = s * x
    mse = float(np.mean((xa[sup] - gs) ** 2))
    peak = float(gs.max() - min(float(gs.min()), 0.0)) or 1.0
    h = 3  # half window: the SSIM map covers the 'valid' positions
    smap = _ssim_map(xa, g, peak)
    inner = sup[h:-h, h:-h]
    return {
        "psnr": 10.0 * math.log10(peak**2 / mse) if mse > 0 else math.inf,
        "ssim": float(smap[inner].mean()) if inner.any() else math.nan,
        "rmse": math.sqrt(mse),
        "scale": s,
        "support_fraction": float(sup.mean()),
    }


# =============================================================================================
# inputs
# =============================================================================================
def _hidden_task(task: Any):
    """A :class:`~nefi.scientist.task.Task` with its hidden truth (Task, bundle or directory)."""
    from ..task import Task

    if isinstance(task, Task):
        t = task
    elif hasattr(task, "to_task") and callable(task.to_task):
        t = task.to_task()
    else:
        t = Task.load(Path(task), hidden=True)
    if t.hidden is None:
        raise ValueError(
            "evaluate() needs the task's hidden truth; load the task directory that holds "
            "hidden.yaml / hidden.npz (Task.load(dir, hidden=True))"
        )
    return t


@dataclass
class _Run:
    """One run, normalized: the evaluated packet and source plus the outcome when there is one."""

    packet: Any
    source: str | None
    model_id: str | None
    recon: Path | None
    outcome: Any = None
    packets: list[tuple[Any, Path | None]] = field(default_factory=list)
    method: dict[str, Any] | None = None  # method.json of a human baseline


def _packet_recon(packet: Any, base: Path | None) -> Path | None:
    rec = getattr(packet, "recon", None)
    if not rec:
        return None
    p = Path(rec)
    if not p.is_absolute() and base is not None:
        p = base / p
    return p


def _from_outcome(outcome: Any) -> _Run:
    run_dir = Path(outcome.run_dir)
    mid = outcome.chosen_model_id
    packets = [(p, _packet_recon(p, run_dir)) for p in outcome.packets]
    chosen = next((p for p in outcome.packets if p.model_id == mid), None)
    if chosen is None or not chosen.ok:
        chosen, mid = outcome.best_evidence, outcome.best_model_id
    source = None
    if mid is not None:
        if mid == outcome.best_model_id and outcome.best_source:
            source = outcome.best_source
        else:
            rel = (outcome.models.get(mid) or {}).get("file")
            if rel and (run_dir / rel).is_file():
                source = (run_dir / rel).read_text()
    recon = _packet_recon(chosen, run_dir) if chosen is not None else None
    return _Run(chosen, source, mid, recon, outcome, packets)


def _from_dir(path: Path) -> _Run:
    from ..evidence import EvidencePacket
    from ..session import OUTCOME_FILE, Outcome

    if (path / OUTCOME_FILE).is_file():
        return _from_outcome(Outcome.load(path))
    ev = path / "evidence.json"
    if not ev.is_file() and (path / "experiment" / "evidence.json").is_file():
        path = path / "experiment"
        ev = path / "evidence.json"
    if not ev.is_file():
        raise FileNotFoundError(f"{path} holds neither outcome.json nor evidence.json")
    packet = EvidencePacket.load(ev)
    src = (path / "model.py").read_text() if (path / "model.py").is_file() else None
    method = None
    if (path / "method.json").is_file():
        try:
            method = json.loads((path / "method.json").read_text())
        except (OSError, ValueError):
            method = None
    return _Run(packet, src, packet.model_id, _packet_recon(packet, path), None, [], method)


def _normalize(run: Any, source: str | None) -> _Run:
    from ..evidence import EvidencePacket

    if isinstance(run, _Run):
        return run
    if isinstance(run, str | Path):
        r = _from_dir(Path(run))
    elif isinstance(run, EvidencePacket):
        r = _Run(run, None, run.model_id, _packet_recon(run, None), None, [])
    elif hasattr(run, "packets") and hasattr(run, "best_evidence"):
        r = _from_outcome(run)
    else:
        raise TypeError(
            "evaluate() takes an Outcome, a run / experiment directory or an EvidencePacket, "
            f"got {type(run).__name__}"
        )
    if source is not None:
        r.source = source
    return r


def _psnr_of(ref: Any, task: Any, mode: str) -> float | None:
    """PSNR of a reference run (literal / oracle): a number, a result dict or a run."""
    if ref is None:
        return None
    if isinstance(ref, int | float):
        return float(ref)
    if isinstance(ref, Mapping):
        v = ref.get("psnr")
        return float(v) if _finite(v) else None
    r = _normalize(ref, None)
    x = _load_field(r.recon)
    v = _field_scores(task, x, task.hidden.field(task.field_name), mode).get("psnr")
    return float(v) if _finite(v) else None


def _load_recon(path: Path | None) -> dict[str, np.ndarray] | None:
    """The arrays of a ``recon.npz`` (``None`` when there is none)."""
    if path is None or not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def _load_field(path: Path | None) -> np.ndarray | None:
    rec = _load_recon(path)
    return None if rec is None else rec.get("field")


def reference_sigma(task: Any) -> np.ndarray | float:
    """The σ of the predictive χ, the same for every model of ``task``: the noise model the task
    declares (``task.data.noise_model``) evaluated on the data, else the task's known σ, else
    the noise map of the data (:func:`~nefi.scientist.runner.data_noise`: σ per entry from the
    local level, estimated from all observed entries), the reference every χ of the task uses.

    Example::

        reference_sigma(task)          # a per-entry map for a task without known noise
    """
    from ..evidence import noise_sigma
    from ..runner import data_noise, data_sigma

    nm = task.data.noise_model
    y = task.data.y
    y = torch.view_as_real(y) if y.is_complex() else y
    if isinstance(nm, Mapping):
        return noise_sigma(nm, y.double())
    if nm == "poisson":
        v = np.abs(y.double().numpy())
        return np.sqrt(np.maximum(v, max(1e-6, 1e-3 * float(v.mean()) if v.size else 1e-6)))
    if task.data.noise_std is None and nm is None:
        ref = data_noise(task)
        if ref.map is not None and ref.per_entry:
            return ref.map
        return float(ref.sigma)
    return float(data_sigma(task)[0])


def predictive_chi(
    recon: Mapping[str, np.ndarray] | None, sigma: np.ndarray | float
) -> tuple[float | None, float | None]:
    """``(χ, RMSE)`` of the prediction on the held-out entries of a ``recon.npz``: the RMS of
    ``(data − prediction) / σ`` and of ``data − prediction`` (``(None, None)`` without a
    prediction or held-out entries).

    Example::

        chi, rmse = predictive_chi(np.load("experiment/recon.npz"), 8.74)
    """
    if recon is None or "prediction" not in recon or "holdout" not in recon:
        return None, None
    y, pred = np.asarray(recon["data"], float), np.asarray(recon["prediction"], float)
    hold = np.asarray(recon["holdout"]).astype(bool)
    if pred.shape != y.shape or hold.shape != y.shape or not hold.any():
        return None, None
    r = (y - pred)[hold]
    if not np.isfinite(r).all():
        return None, None
    s = np.broadcast_to(np.asarray(sigma, dtype=float), y.shape)[hold]
    return float(np.sqrt(np.mean((r / s) ** 2))), float(np.sqrt(np.mean(r**2)))


# =============================================================================================
# evaluate
# =============================================================================================
def evaluate(
    task: Any,
    outcome_or_packet_dir: Any,
    *,
    literal: Any = None,
    oracle: Any = None,
    source: str | None = None,
    rounds_detail: bool = True,
) -> dict[str, Any]:
    """Score one run against the hidden truth (see the module docstring).

    Args:
        task: the task with its hidden truth (a :class:`~nefi.scientist.task.Task`, a
            :class:`~nefi.scientist.bench.tasks.TaskBundle` or a task directory with hidden
            files).
        outcome_or_packet_dir: an :class:`~nefi.scientist.session.Outcome`, a session run
            directory (``outcome.json``), an experiment directory (``evidence.json``,
            ``recon.npz``, ``model.py``; also the parent of an ``experiment/`` folder), or an
            :class:`~nefi.scientist.evidence.EvidencePacket` (pass ``source=``).
        literal, oracle: the literal / oracle run of the same task (any of the above, a result
            dict or a PSNR number) for ``psnr_gain`` and ``oracle_gap``.
        source: the model source when it cannot be found next to the packet.
        rounds_detail: add ``rounds_detail`` (per experiment: model id, score, χ, acceptance,
            PSNR) for outcomes.

    Returns:
        A JSON-safe dict of metrics, verdicts and costs (non-finite numbers become ``None``).
    """
    t = _hidden_task(task)
    hidden = t.hidden
    rubric = dict(hidden.rubric or {})
    real = is_real_task(rubric)
    mode = str(rubric.get("align", "none"))
    gt = hidden.field(t.field_name)
    run = _normalize(outcome_or_packet_dir, source)
    p = run.packet
    res: dict[str, Any] = {
        "task": hidden.extra.get("benchmark_task", t.name),
        "public_task": t.name,
        "ok": bool(p is not None and p.ok),
        "model_id": run.model_id,
        "align": mode,
    }
    recon = _load_recon(run.recon) if res["ok"] else None
    x = None if recon is None else recon.get("field")
    m = _field_scores(t, x, gt, mode)
    res.update(psnr=m.get("psnr"), ssim=m.get("ssim"), rmse=m.get("rmse"))
    if real:  # the task's own metrics (no pixel truth)
        res.update({k: v for k, v in m.items() if k not in ("psnr", "ssim", "rmse")})
    sigma_ref = reference_sigma(t)
    pchi, prmse = predictive_chi(recon, sigma_ref)
    res.update(
        predictive_chi=pchi,
        predictive_rmse=prmse,
        holdout_kind=t.holdout.kind if t.holdout.active else "none",
        sigma_ref=float(np.mean(sigma_ref)),
    )
    if run.method is not None:
        res["method"] = run.method
    chi = None if p is None else p.chi_holdout
    res.update(
        chi_holdout=chi,
        chi_fit=None if p is None else p.chi_fit,
        structure=None if (p is None or not p.ok) else p.structure,
        score=None if p is None else p.score,
        accepted=bool(p is not None and p.accepted),
        fit_ok=bool(_finite(chi) and FIT_OK_BAND[0] <= float(chi) <= FIT_OK_BAND[1]),
        params={} if p is None else {k: float(v) for k, v in p.params.items()},
        error=None if (p is None or p.ok) else (p.error or p.verdict),
    )
    if p is None:
        res["error"] = "the run has no evaluated model (no successful experiment)"
    rub = check_rubric(rubric, run.source, res["params"]) if run.source else None
    if rub is None:
        res.update(mechanism="missing", mechanism_checks="", rubric=None)
    else:
        res.update(mechanism=rub["mechanism"], mechanism_checks=rubric_summary(rub), rubric=rub)
    if real:  # nothing was planted: record which mechanisms the model contains
        present = [c["id"] for c in (rub or {}).get("structure", []) if c["passed"]]
        res.update(mechanism="real", mechanisms_present=present)
    lit = _psnr_of(literal, t, mode)
    orc = _psnr_of(oracle, t, mode)
    res["psnr_literal"], res["psnr_oracle"] = lit, orc
    res["psnr_gain"] = res["psnr"] - lit if (_finite(res["psnr"]) and lit is not None) else None
    res["oracle_gap"] = orc - res["psnr"] if (_finite(res["psnr"]) and orc is not None) else None
    res.update(_costs(run))
    if rounds_detail and run.outcome is not None:
        res["rounds_detail"] = _rounds(run, t, gt, mode, sigma_ref)
    return _jsonable(res)


def _costs(run: _Run) -> dict[str, Any]:
    o = run.outcome
    if o is None:
        p = run.packet
        secs = 0.0
        if p is not None and p.run is not None:
            secs = float(p.run.seconds) + float(p.run.setup_seconds)
        out = dict.fromkeys(_RESULT_KEYS_COST, 0)
        out.update(rounds=1, experiments=1, models_proposed=1, seconds=secs, compute_seconds=secs)
        out.update(active_seconds=secs, agent_seconds=None)  # no agent
        out.update(cost_usd=0.0, stop_reason="fixed_model", driver="fixed", backend=None)
        out.update(best_model_id=run.model_id, chosen_model_id=run.model_id)
        return out
    u = o.usage
    agent_s = getattr(o, "agent_seconds", None)
    return {
        "rounds": int(o.rounds),
        "max_rounds": int(o.max_rounds),
        "experiments": len(o.packets),
        "models_proposed": len(o.models),
        "input_tokens": int(u.input_tokens),
        "output_tokens": int(u.output_tokens),
        "cache_read_input_tokens": int(u.cache_read_input_tokens),
        "cache_creation_input_tokens": int(u.cache_creation_input_tokens),
        "total_tokens": int(u.total_tokens),
        "requests": int(u.requests),
        "cost_usd": float(u.cost_usd),
        "seconds": float(o.seconds),
        "compute_seconds": float(o.compute_seconds),
        "active_seconds": float(getattr(o, "active_seconds", 0.0) or 0.0),
        "agent_seconds": None if agent_s is None else float(agent_s),
        "stop_reason": o.stop_reason,
        "driver": o.driver,
        "backend": o.backend,
        "best_model_id": o.best_model_id,
        "chosen_model_id": o.chosen_model_id,
        "agent_accepted": bool(o.accepted),
        "discovered_physics": (o.finish or {}).get("discovered_physics"),
    }


def _rounds(
    run: _Run, task: Any, gt: Any, mode: str, sigma_ref: np.ndarray | float
) -> list[dict[str, Any]]:
    real = is_real_task(task.hidden.rubric)
    out = []
    for i, (p, rec) in enumerate(run.packets, start=1):
        recon = _load_recon(rec) if p.ok else None
        x = None if recon is None else recon.get("field")
        sc = _field_scores(task, x, gt, mode)
        entry = {
            "round": i,
            "model_id": p.model_id,
            "ok": bool(p.ok),
            "score": p.score if p.ok else None,
            "chi_holdout": p.chi_holdout,
            "predictive_chi": predictive_chi(recon, sigma_ref)[0],
            "accepted": bool(p.accepted),
            "psnr": sc.get("psnr"),
        }
        if real:
            entry.update({k: sc[k] for k in REAL_ROUND_KEYS if k in sc and k != "psnr"})
        out.append(entry)
    return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return v
    if isinstance(v, int):
        return int(v)
    if isinstance(v, float | np.floating):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, Path):
        return str(v)
    return v


def write_result(path: str | Path, result: Mapping[str, Any]) -> Path:
    """Write ``result.json`` atomically."""
    import os

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(_jsonable(dict(result)), indent=1, ensure_ascii=False))
    os.replace(tmp, p)
    return p


__all__ = [
    "FIT_OK_BAND",
    "MECHANISM_LEVELS",
    "REAL_METRICS",
    "SourceFacts",
    "align",
    "check_rubric",
    "ct_support_metrics",
    "evaluate",
    "field_metrics",
    "is_real_task",
    "name_matches",
    "predictive_chi",
    "pvc_defect_metrics",
    "real_task_metrics",
    "reference_sigma",
    "register_real_metric",
    "rubric_summary",
    "source_facts",
    "write_result",
]
