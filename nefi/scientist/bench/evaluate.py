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
"""

from __future__ import annotations

import ast
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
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
        error: why the source could not be parsed (then everything else is empty).
    """

    calls: set[str] = field(default_factory=set)
    call_nodes: dict[str, list[ast.Call]] = field(default_factory=dict)
    param_names: list[str] = field(default_factory=list)
    constants: dict[str, list[float]] = field(default_factory=dict)
    noise: Any = "auto"
    one_minus_exp: bool = False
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


def source_facts(source: str) -> SourceFacts:
    """Parse ``source`` and collect the facts the rubric checks use."""
    facts = SourceFacts()
    try:
        tree = ast.parse(source or "")
    except SyntaxError as e:
        facts.error = f"syntax error in the model source: {e.msg} (line {e.lineno})"
        return facts
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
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
    return _Run(packet, src, packet.model_id, _packet_recon(packet, path), None, [])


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
    gt = task.hidden.field(task.field_name)
    if x is None or gt is None:
        return None
    v = field_metrics(x, gt, mode)["psnr"]
    return v if _finite(v) else None


def _load_field(path: Path | None) -> np.ndarray | None:
    if path is None or not Path(path).is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return np.array(z["field"]) if "field" in z.files else None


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
    x = _load_field(run.recon) if res["ok"] else None
    m = field_metrics(x, gt, mode) if (x is not None and gt is not None) else {}
    res.update(psnr=m.get("psnr"), ssim=m.get("ssim"), rmse=m.get("rmse"))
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
    lit = _psnr_of(literal, t, mode)
    orc = _psnr_of(oracle, t, mode)
    res["psnr_literal"], res["psnr_oracle"] = lit, orc
    res["psnr_gain"] = res["psnr"] - lit if (_finite(res["psnr"]) and lit is not None) else None
    res["oracle_gap"] = orc - res["psnr"] if (_finite(res["psnr"]) and orc is not None) else None
    res.update(_costs(run))
    if rounds_detail and run.outcome is not None:
        res["rounds_detail"] = _rounds(run, gt, mode)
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


def _rounds(run: _Run, gt: Any, mode: str) -> list[dict[str, Any]]:
    out = []
    for i, (p, rec) in enumerate(run.packets, start=1):
        x = _load_field(rec) if p.ok else None
        v = field_metrics(x, gt, mode)["psnr"] if (x is not None and gt is not None) else None
        out.append(
            {
                "round": i,
                "model_id": p.model_id,
                "ok": bool(p.ok),
                "score": p.score if p.ok else None,
                "chi_holdout": p.chi_holdout,
                "accepted": bool(p.accepted),
                "psnr": v,
            }
        )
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
    "SourceFacts",
    "align",
    "check_rubric",
    "evaluate",
    "field_metrics",
    "name_matches",
    "rubric_summary",
    "source_facts",
    "write_result",
]
