"""``python -m nefi.scientist.runner WORKDIR``: one experiment with one model file.

The sandbox (:func:`nefi.scientist.sandbox.run`) starts this module in a fresh process. It reads
``WORKDIR/job.json`` and ``WORKDIR/model.py`` and

1. applies its resource limits, loads the public part of the task (never ``hidden.*``) and the
   model file (validated again, executed with restricted builtins);
2. builds ``Measurement(y, mask = observed & ~holdout, noise_std = σ)`` with σ known or estimated
   from all observed entries (:func:`data_noise`, the same for every model: on a task whose
   noise is not known, the noise map of the data, σ per entry from the local level, which is
   then the reference of every χ, the structure score and the acceptance whatever the model's
   ``NOISE``; the map never weights the fit: ``NOISE = "auto"`` fits with nefi's single global
   estimate of the noise level when the map varies over the entries), registers the
   measurement as the recording of ``data_stat`` (:mod:`nefi.scientist.data_context`), wraps
   ``forward(x, p)`` and its bounded parameters in
   ``FunctionOperator(NuisanceForward(...), trainable=True)`` and calls
   :func:`nefi.from_forward` with the model's prior, noise model, representation and budget
   (the model budget can only lower the task budget). ``NOISE = "auto"`` takes the noise model
   the task declares, if any (:func:`experiment_noise`). A signal-dependent ``NOISE`` dict
   (``affine`` / ``poisson_gaussian``) makes the data term the weighted least squares
   ``mean((y − pred)² / σ²)`` with σ per entry from the data (``Measurement.noise_std``, a
   tensor; :func:`weight_data_term`), since the prediction is not known before the fit;
3. inverts (CUDA when available, else CPU; seeded and deterministic for a seed). The noise floor
   ends the fit once annealing has finished: nefi's Gaussian rule ``RMSE ≤ τ σ`` for
   ``NOISE = "auto"``, for ``NOISE = "poisson"`` :class:`PoissonDiscrepancyStop` (mean
   Poisson deviance per fitted entry ``≤ τ²``) and for a signal-dependent model
   :class:`WeightedDiscrepancyStop` (mean ``(residual / σ)²`` per fitted entry ``≤ τ²``), all
   with ``τ = 1``. An early stop (the patience of the ``"thorough"`` budget) returns the stage
   to the best state it measured, and ``run.decisions["early_stop"]`` says so
   (:func:`best_state_note`);
4. writes ``evidence.json`` (:class:`~nefi.scientist.evidence.EvidencePacket`; χ with the σ of
   the final prediction under the model's noise, and with a whole-slice hold-out the χ of every
   slice), ``recon.npz`` (field, prediction, data, residual, masks, σ) and the figures
   ``panel.png``, ``panel_misfit.png``, ``residual_spectrum.png`` and ``fit_curve.png`` (for
   Poisson data the fit curve is the mean deviance per fitted entry, for a signal-dependent
   model the mean ``(residual / σ)²``; both have the noise floor 1).

5. stores the solution in ``state.pt`` (:data:`STATE_FILE`): the field's parameters
   (``state_dict``), the final field values and the nuisance estimates in natural units — what a
   later model's ``WARM_START`` starts from.

The session may put ``options.json`` (:data:`OPTIONS_FILE`) next to ``job.json``:
``{"warm_start": {"model_id", "state", "params"}}`` starts the inversion from a stored solution
(:func:`warm_start`: the field when its parameters fit this model's representation and reproduce
the stored field, and every ``PARAMS`` entry of the same name; with a restored field the
annealing is skipped and the learning rate lowered by :data:`WARM_LR_FACTOR` after a warm-up,
so the fit continues from that solution, and a restored solution that already meets the noise
floor is kept unchanged — the solver's stop would otherwise follow one optimizer step), and
``{"budget_override": true}`` makes the job budget replace a ``BUDGET`` of the model file
(polishing).

It always exits 0: any exception is written to ``evidence.json["error"]`` with a short traceback
of the model-file frames, so the agent can fix its model.

A job with ``dry_run`` set (:func:`nefi.scientist.sandbox.dry_run`, a proposal's check before it
is registered) does no experiment: :func:`dry_run_job` loads the model file and evaluates its
forward once on the CPU, ``PARAMS`` at their initial values and the field constant at the start
level of its ``PRIOR`` (:func:`start_level`), and ``dry_run.json`` says whether the output is a
finite tensor of the data's shape that depends differentiably on the field.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..solve.callbacks import Callback
from . import data_context
from .evidence import (
    BEST_STATE_DECISION,
    EvidencePacket,
    RunStats,
    compute_evidence,
    field_stats,
    noise_sigma,
    plot_fit_curve,
    plot_panel,
    plot_residual_spectrum,
    sigma_map,
)
from .model_spec import ModelSpec, NuisanceForward, load_module, noise_label, validate
from .sandbox import DRY_RUN_FILE, EVIDENCE_FILE, FIGURE_FILES, JOB_FILE, RECON_FILE, Job
from .task import Task

log = logging.getLogger("nefi.scientist")

#: noise-floor factor ``τ`` of the Poisson discrepancy stop (nefi's Gaussian rule uses τ = 1 too)
POISSON_TAU = 1.0
#: noise-floor factor ``τ`` of the discrepancy stop of a signal-dependent noise model
WEIGHTED_TAU = 1.0
#: the stored solution of an experiment (field parameters and values, nuisance estimates)
STATE_FILE = "state.pt"
#: optional settings the session writes next to ``job.json`` (warm start, budget override)
OPTIONS_FILE = "options.json"
#: learning-rate factor of an inversion that continues from a restored field
WARM_LR_FACTOR = 0.3
#: the learning rate of a restored field ramps up over at most this many steps
WARM_WARMUP_STEPS = 50
#: a restored field must reproduce the stored one to this relative difference
WARM_FIELD_TOL = 0.02
#: CPU threads of a dry run (one forward evaluation next to running experiments)
DRY_RUN_THREADS = 4


def global_sigma(task: Task) -> tuple[float, str, bool, str]:
    """The task's known σ, else nefi's single global estimate
    (:func:`nefi.auto.estimate_noise`, a Laplacian stencil) on all observed entries:
    ``(σ, source, estimated, method)``."""
    from nefi.auto import estimate_noise
    from nefi.measurement import Measurement

    if task.data.noise_std is not None:
        return float(task.data.noise_std), "known", False, "known"
    probe = Measurement(task.data.y.clone(), mask=task.observed_mask().float())
    sigma = float(estimate_noise(probe, store=True))
    method = str(probe.meta.get("noise_estimator", "auto"))
    return sigma, f"estimated ({method})", True, method


@dataclass
class DataNoise:
    """The noise reference of a task's data (:func:`data_noise`).

    Attributes:
        sigma: one σ (known; else the global estimate, or the RMS of the map).
        source: where it comes from (``"known"``, ``"estimated (…)"``).
        estimated: not known.
        method: the estimator.
        map: per-entry σ of the data (real-stacked for complex data) on a task whose noise is
            not known, the shared reference of every χ; ``None`` when the noise is known.
        nlf: the noise level function behind the map (``None`` when the noise is known).
    """

    sigma: float
    source: str
    estimated: bool
    method: str
    map: np.ndarray | None = None
    nlf: Any = None

    @property
    def per_entry(self) -> bool:
        """The map varies over the entries (a non-flat noise level function)."""
        return self.nlf is not None and not self.nlf.constant


def data_noise(task: Task) -> DataNoise:
    """The noise reference of the data themselves, shared by every model of a task.

    A task with known noise (``noise_std`` or ``noise_model`` set) keeps its σ as before (the
    known σ, else nefi's global estimate) and has no map. Otherwise the reference is the noise
    map of the data (:func:`nefi.scientist.noise.estimate_noise_level_function` on all observed
    entries, held-out ones included; σ per entry from the local level of the data), and
    ``sigma`` is its RMS; data too small for a noise level function keep nefi's global
    estimate as a constant map. It depends on the data only, so every model, baseline and
    benchmark score of a recording uses the same reference.

    Example::

        ref = data_noise(task)
        ref.map.shape == tuple(task.data.y.shape)      # unknown noise
        ref.nlf.levels, ref.nlf.sigmas                  # the noise level function
    """
    from .noise import estimate_noise_level_function

    if task.data.noise_std is not None or task.data.noise_model is not None:
        return DataNoise(*global_sigma(task))
    y_r = _real(task.data.y).double().numpy()
    obs_r = _expand_mask(task.observed_mask(), bool(task.data.y.is_complex())).numpy()
    nlf = estimate_noise_level_function(y_r, obs_r)
    if nlf.fallback:  # nefi's global estimate, exactly as before
        sigma, source, estimated, method = global_sigma(task)
        nlf.sigma_constant = sigma
        nlf.sigmas = np.array([sigma])
        nlf.global_rms = sigma
        return DataNoise(sigma, source, estimated, method, np.full(y_r.shape, sigma), nlf)
    smap = nlf.sigma_map(y_r, obs_r)
    return DataNoise(float(nlf.global_rms), nlf.source, True, nlf.estimator, smap, nlf)


def data_sigma(task: Task) -> tuple[float, str, bool, str]:
    """The noise level of the data themselves as one number: ``(σ, source, estimated, method)``.

    The task's known σ (or, with a declared noise model, nefi's global estimate); on a task
    whose noise is not known the RMS of its noise map (:func:`data_noise`), with a source that
    names the estimator. It depends on the data only, so every model, baseline and benchmark
    score of a task uses the same value.

    Example::

        sigma, source, estimated, method = data_sigma(task)   # e.g. 4.1, "estimated (...)"
    """
    ref = data_noise(task)
    return ref.sigma, ref.source, ref.estimated, ref.method


def experiment_noise(spec_noise: Any, task: Task) -> Any:
    """The noise model of an experiment: the model file's ``NOISE``, or, for ``NOISE = "auto"``,
    the noise model the task declares (``task.data.noise_model``) when there is one."""
    if spec_noise == "auto" and task.data.noise_model is not None:
        return task.data.noise_model
    return spec_noise


class WeightedDiscrepancyStop(Callback):
    """Discrepancy stop of a signal-dependent ``NOISE``: end the native-resolution stage once the
    mean of ``(residual / σ)²`` over the fitted entries is at most ``τ²`` (σ per entry: the
    measurement's ``noise_std``; ``τ = 1``: the noise floor).

    The counterpart of nefi's Gaussian rule ``RMSE ≤ τ σ`` for per-entry noise levels; like it,
    it is only checked once the annealing of the stage has finished. The stage then ends with
    the stop reason ``"discrepancy"``.

    Args:
        tau: noise-floor factor ``τ``.
    """

    def __init__(self, tau: float = WEIGHTED_TAU) -> None:
        self.tau = float(tau)
        self._obs: Any = None

    def on_stage_start(self, solver: Any, stage_idx: int, stage: Any) -> None:
        p = solver.problem
        native = stage.shape is None or tuple(stage.shape) == tuple(p.domain.shape)
        self._obs = p.measurement.to(solver.device, solver.dtype) if native else None

    def on_step(self, solver: Any, state: Any) -> None:
        obs = self._obs
        if obs is None or obs.noise_std is None or state.pred is None or state.progress < 1.0:
            return
        with torch.no_grad():
            pred = state.pred.detach()
            if tuple(pred.shape) != tuple(obs.data.shape):
                return
            s = torch.as_tensor(obs.noise_std, device=pred.device, dtype=pred.dtype)
            chi2 = float(obs.masked_mean(((pred - obs.data) / s.clamp_min(1e-30)) ** 2))
        if chi2 <= self.tau**2:
            solver.stop_stage = "discrepancy"


def weight_data_term(problem: Any) -> float:
    """Make the data term of ``problem`` the noise-weighted least squares
    ``mean((pred − y)² / σ²)`` (σ: the measurement's per-entry ``noise_std``) and rescale its
    weight so that it is worth 1 at the initial iterate, as nefi's automatic balancing makes
    every data term (the prior strengths stay relative to it). Returns the new weight."""
    from nefi.losses.data import MSE

    term = MSE(name="data", noise_aware=True)
    problem.losses.terms["data"] = term
    stages = problem.curriculum.stages if problem.curriculum is not None else []
    shape = stages[0].shape if stages else None
    with torch.no_grad():
        v = float(term(problem.context(shape, 1.0)))
    w = 1.0 / v if (math.isfinite(v) and v > 1e-30) else 1.0
    problem.losses.weights["data"] = w
    return w


def poisson_deviance(y: torch.Tensor, mu: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """Mean Poisson deviance per entry, ``2 [y ln(y / μ) − (y − μ)]`` (``0 ln 0 = 0``), over the
    entries where ``mask`` is set. For Poisson counts it is ≈ 1 at the true mean (the noise
    floor), the counterpart of ``(RMSE / σ)²`` for Gaussian noise.

    Example::

        y = torch.poisson(torch.full((64, 64), 8.0))
        poisson_deviance(y, torch.full_like(y, 8.0))          # ≈ 1
    """
    mu = mu.clamp_min(1e-8)
    d = 2.0 * (torch.xlogy(y, y) - y * torch.log(mu) - (y - mu))
    if mask is None:
        return float(d.mean())
    m = mask.to(d.dtype).expand_as(d)
    return float((d * m).sum() / m.sum().clamp_min(1.0))


class PoissonDiscrepancyStop(Callback):
    """Discrepancy stop for ``NOISE = "poisson"``: end the native-resolution stage once the mean
    Poisson deviance per fitted entry is at most ``τ²`` (``τ = 1``: the Poisson noise floor).

    It is the counterpart of nefi's Gaussian rule ``RMSE ≤ τ σ`` (``discrepancy_tau``) and, like
    it, is only checked once the annealing of the stage has finished (``progress ≥ 1``), so
    frequency bands that were never trained are not switched on at the stop. The stage then ends
    with the stop reason ``"discrepancy"``.

    Args:
        tau: noise-floor factor ``τ``.
    """

    def __init__(self, tau: float = POISSON_TAU) -> None:
        self.tau = float(tau)
        self._obs: Any = None

    def on_stage_start(self, solver: Any, stage_idx: int, stage: Any) -> None:
        p = solver.problem
        native = stage.shape is None or tuple(stage.shape) == tuple(p.domain.shape)
        # coarse stages see block averages of the counts, which are not Poisson distributed
        self._obs = p.measurement.to(solver.device, solver.dtype) if native else None

    def on_step(self, solver: Any, state: Any) -> None:
        if self._obs is None or state.pred is None or state.progress < 1.0:
            return
        with torch.no_grad():
            pred = state.pred.detach()
            if tuple(pred.shape) != tuple(self._obs.data.shape):
                return
            dev = poisson_deviance(self._obs.data.to(pred), pred, self._obs.mask)
        if dev <= self.tau**2:
            solver.stop_stage = "discrepancy"


def effective_budget(
    task_budget: str | int, model_budget: str | int | None, shape: Any
) -> str | int:
    """The smaller of the task budget and the model's ``BUDGET`` (a model can only lower it;
    without a ``BUDGET`` the task budget applies)."""
    from ..auto import budget_steps

    if model_budget is None:
        return task_budget
    t, m = budget_steps(task_budget, shape), budget_steps(model_budget, shape)
    return task_budget if t <= m else model_budget


def read_options(workdir: Path) -> dict[str, Any]:
    """The session's ``options.json`` of an experiment directory (``{}`` when there is none)."""
    p = Path(workdir) / OPTIONS_FILE
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        log.warning("ignoring unreadable %s", p)
        return {}
    return d if isinstance(d, dict) else {}


def save_state(
    workdir: Path, problem: Any, nuisance: NuisanceForward, spec: ModelSpec, x: torch.Tensor
) -> Path | None:
    """Write ``state.pt``: the field's parameters and values and the nuisance estimates."""
    path = Path(workdir) / STATE_FILE
    try:
        torch.save(
            {
                "format": 1,
                "model_id": spec.model_id,
                "field": {k: v.detach().cpu() for k, v in problem.field.state_dict().items()},
                "x": x.detach().cpu().float(),
                "params": nuisance.estimates(),
                "representation": spec.representation,
                "prior": spec.prior,
            },
            path,
        )
    except Exception as e:  # noqa: BLE001 - a missing state only disables warm starts from it
        log.warning("could not store the experiment state: %s", e)
        return None
    return path


def warm_start(
    problem: Any,
    nuisance: NuisanceForward,
    spec: ModelSpec,
    ws: dict[str, Any],
    field_name: str,
) -> tuple[str, bool]:
    """Start ``problem`` from a stored solution: ``(decision text, field restored)``.

    Every ``PARAMS`` entry that the source estimated under the same name starts from that
    estimate (clamped into this model's bracket). The field's parameters are restored when they
    have the same names and shapes (the same representation on the same grid) and reproduce the
    stored field to :data:`WARM_FIELD_TOL` (the same prior head); the annealing of the
    curriculum is then switched off, its learning rate multiplied by :data:`WARM_LR_FACTOR` and
    warmed up over the first steps (:data:`WARM_WARMUP_STEPS`: a full-size first optimizer step
    would shake a converged field), so the fit continues from the stored solution instead of
    starting over. Otherwise the field starts cold.
    """
    src = str(ws.get("model_id") or "the stored model")
    state: Any = None
    if ws.get("state"):
        try:
            state = torch.load(str(ws["state"]), map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001 - fall back to the parameters of the packet
            log.warning("cannot read the warm-start state %s: %s", ws["state"], e)
    values: dict[str, float] = {}
    for source in (
        ws.get("params"),
        (state or {}).get("params") if isinstance(state, dict) else None,
    ):
        for k, v in dict(source or {}).items():
            try:
                if math.isfinite(float(v)):
                    values[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
    shared = [k for k in spec.params if k in values]
    with torch.no_grad():
        for k in shared:
            nuisance.raw[k].fill_(spec.params[k].to_raw(values[k]))
    parts = [
        f"warm start from {src}: "
        + (f"PARAMS {', '.join(shared)}" if shared else "no shared PARAMS")
    ]
    restored, why = False, "no stored field"
    fstate = state.get("field") if isinstance(state, dict) else None
    if isinstance(fstate, dict):
        own = problem.field.state_dict()
        same = set(own) == set(fstate) and all(
            tuple(own[k].shape) == tuple(fstate[k].shape) for k in own
        )
        if not same:
            why = "the representation differs"
        else:
            cold = {k: v.detach().clone() for k, v in own.items()}
            problem.field.load_state_dict(fstate)
            ref = state.get("x")
            rel = math.inf
            if torch.is_tensor(ref):
                coords = problem.domain.coords(device=problem.device, dtype=problem.dtype)
                with torch.no_grad():
                    now = problem.field(coords, 1.0)[field_name].detach().cpu().double()
                ref = ref.double()
                if tuple(now.shape) == tuple(ref.shape):
                    rel = float((now - ref).norm() / ref.norm().clamp_min(1e-12))
            if rel <= WARM_FIELD_TOL:
                restored = True
            else:
                problem.field.load_state_dict(cold)
                why = f"the stored field does not reproduce under this prior (difference {rel:.2g})"
    if restored:
        stages = problem.curriculum.stages if problem.curriculum is not None else []
        for st in stages:
            st.anneal = False
            st.lr *= WARM_LR_FACTOR
            st.lr_schedule = "warmup_cosine"
            st.warmup_steps = max(1, min(WARM_WARMUP_STEPS, st.steps // 10))
        parts.append(
            f"field restored (annealing off, learning rate × {WARM_LR_FACTOR:g} after a warm-up)"
        )
    else:
        parts.append(f"field cold ({why})")
    return ", ".join(parts), restored


def stopped_at_once(result: Any) -> bool:
    """True when the inversion stopped at the noise floor on its first step: the state it
    started from already met the floor (the solver's stop follows one optimizer step)."""
    stages = getattr(result, "stage_results", None) or []
    if not stages:
        return False
    last = stages[-1]
    return str(last.get("stop")) == "discrepancy" and int(last.get("steps", 0)) <= 1


def best_state_note(stage: dict[str, Any]) -> str:
    """What an early stop did, for ``run.decisions["early_stop"]``: the solver returned the stage
    to the best state it measured (``stage_results[i]["best_step"]``, ``"best_restored"``)."""
    step, loss = stage.get("best_step"), stage.get("best_data_loss")
    value = "" if loss is None else f", data loss {float(loss):.4g}"
    head = f"stage {stage.get('name')}: early stop after {stage.get('steps')} steps; "
    if step == 0:
        return (
            head + "no step lowered the data loss below that of the state the stage started "
            f"from (step 0{value}), which was restored"
        )
    return head + f"the best state it measured (step {step}{value}) was restored"


def short_traceback(exc: BaseException, limit: int = 2500) -> str:
    """The exception chain with the frames that belong to the model file (``model_*.py``)."""
    chain: list[BaseException] = []
    e: BaseException | None = exc
    while e is not None and e not in chain and len(chain) < 5:
        chain.append(e)
        e = e.__cause__ or e.__context__
    frames: list[traceback.FrameSummary] = []
    for c in chain:
        fs = [
            f
            for f in traceback.extract_tb(c.__traceback__)
            # the model files (model_v3.py, …), not nefi's own model_spec.py
            if Path(f.filename).name.startswith("model_")
            and Path(f.filename).name != "model_spec.py"
        ]
        if fs:
            frames = fs
    lines = []
    if frames:
        lines.append("Traceback (model file):")
        for f in frames[-6:]:
            lines.append(f'  File "{Path(f.filename).name}", line {f.lineno}, in {f.name}')
            if f.line:
                lines.append(f"    {f.line.strip()}")
    for c in chain:
        msg = "".join(traceback.format_exception_only(type(c), c)).strip()
        if msg not in lines:
            lines.append(msg)
    text = "\n".join(lines)
    return text if len(text) <= limit else text[: limit - 20] + "\n… (truncated)"


class DryRunError(Exception):
    """A problem a dry run found; the message is written for the agent, ``info`` holds the
    field level the forward was evaluated at."""

    def __init__(self, message: str, **info: Any) -> None:
        super().__init__(message)
        self.info = info


def start_level(prior: str, ndim: int | None = None) -> tuple[float, str]:
    """The constant field value of a dry run, and where it comes from.

    It is the value the field of ``prior``'s head starts at — where an experiment's setup
    first evaluates the forward (nefi's own check of shape and finiteness), before the field's
    level is fitted to the data: 1 for ``nonnegative``, ``positive`` and ``sparse`` (their level
    is fitted later), the ``init`` a prior states, the midpoint of ``bounded`` and ``binary``,
    the offset (0) of ``unconstrained``; 0 when the head gives no start value.

    Example::

        start_level("nonnegative + piecewise_constant")   # (1.0, "the start value of PRIOR …")
        start_level("bounded(lo=0.003, hi=0.25)")          # (0.1265, …)
    """
    try:
        from nefi.priors import combine

        head = combine(prior, ndim=ndim).base_head()
        n = int(getattr(head, "n_in", 1))
        bias = head.init_bias()
        raw = torch.tensor([float(b) for b in bias] if bias else [0.0] * n).view(1, n)
        with torch.no_grad():
            value = float(head(raw, {}, 1.0).reshape(-1)[0])
    except Exception:  # noqa: BLE001 - an exotic head: no known start value
        return 0.0, "zeros: the start value of the PRIOR's head is not known"
    if not math.isfinite(value):
        return 0.0, "zeros: the start value of the PRIOR's head is not finite"
    return value, f"the start value of PRIOR {prior!r}"


def dry_run_job(workdir: Path, job: Job) -> dict[str, Any]:
    """A proposal's dry run (``job.dry_run``): load the model file and evaluate ``forward(x, p)``
    once on the CPU, with every ``PARAMS`` entry at its initial value and ``x`` constant at
    :func:`start_level` of the file's ``PRIOR``.

    Raises :class:`DryRunError` when loading the file or the forward raises (with the model-file
    lines of the traceback), when the output is not a tensor of the data's shape (complex
    outputs count as stacked real and imaginary parts, as in an experiment), when it holds NaN
    or infinite values, or when it does not depend differentiably on ``x`` — each of which would
    end an experiment at its setup. Returns the level, the output's shape and range, the time of
    the forward evaluation and warnings (a non-finite gradient).
    """
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(max(1, min(DRY_RUN_THREADS, torch.get_num_threads())))
    task = Task.load(job.task_dir, hidden=False)
    source = (workdir / job.model_file).read_text()
    spec = validate(source, model_id=job.model_id)
    level, origin = start_level(spec.prior, len(task.shape))
    info: dict[str, Any] = {"level": level, "level_source": origin}
    # data_stat reads the recording, at module level and inside forward
    data_context.set_recording(task.data.y, task.observed_mask(), device="cpu")
    try:
        return _dry_run_forward(workdir, job, task, source, spec, level, origin, info)
    finally:
        data_context.clear_recording()


def _dry_run_forward(
    workdir: Path,
    job: Job,
    task: Task,
    source: str,
    spec: ModelSpec,
    level: float,
    origin: str,
    info: dict[str, Any],
) -> dict[str, Any]:
    try:
        module = load_module(source, filename=f"model_{job.model_id}.py", check=False)
    except Exception as e:  # noqa: BLE001 - reported to the agent
        raise DryRunError(
            "loading the model file failed (its module-level code raised):\n" + short_traceback(e),
            **info,
        ) from e
    fwd = module.__dict__.get("forward")
    if not callable(fwd):
        raise DryRunError("the model file does not define a callable forward(x, p)", **info)
    nuisance = NuisanceForward(fwd, spec.params)
    where = f"at a constant field x = {level:.4g} ({origin}) with PARAMS at their init values"
    # not a leaf, like the field an experiment passes: the gradient is taken w.r.t. x0
    x0 = torch.full(tuple(task.shape), float(level), dtype=torch.float32, requires_grad=True)
    x = x0.clone()
    t0 = time.perf_counter()
    try:
        y = nuisance(x)
    except Exception as e:  # noqa: BLE001 - reported to the agent
        raise DryRunError(
            f"forward(x, p) raised an exception {where}:\n{short_traceback(e)}", **info
        ) from e
    seconds = time.perf_counter() - t0
    if not torch.is_tensor(y):
        raise DryRunError(
            f"forward(x, p) returned {type(y).__name__} {where}; it must return a torch tensor "
            "with the data's shape (torch operations end to end, no .numpy() or .item())",
            **info,
        )
    data = task.data.y
    y_r = _real(y)
    if tuple(y_r.shape) != tuple(_real(data).shape):
        kind = " (complex)" if y.is_complex() else ""
        msg = (
            f"forward(x, p) returned shape {tuple(y.shape)}{kind} but the data have shape "
            f"{tuple(data.shape)}{' (complex)' if data.is_complex() else ''}"
        )
        if y.is_complex() and not data.is_complex():
            msg += "; the data are real: return the measured real quantity (an intensity |u|²)"
        elif data.is_complex() and not y.is_complex():
            msg += "; the data are complex: return a complex tensor of the data's shape"
        else:
            msg += (
                "; return exactly the measured quantity with the data's shape (the field x has "
                f"the task's unknown shape {tuple(task.shape)})"
            )
        raise DryRunError(msg, **info)
    finite = torch.isfinite(y_r)
    if not bool(finite.all()):
        n_nan, n_inf = int(torch.isnan(y_r).sum()), int(torch.isinf(y_r).sum())
        raise DryRunError(
            f"forward(x, p) returned non-finite values ({n_nan} NaN and {n_inf} infinite of "
            f"{y_r.numel()} entries) {where}, so an experiment would stop at its setup. Guard "
            "the operations that leave their domain at such values: an exp that underflows to "
            "0 followed by a log (−ln 0 = inf; take −ln(exp(−a)) as a, or clamp the argument "
            "of the log), a division by a vanishing denominator, a sqrt or log of a negative "
            "number, an overflowing exp or power",
            **info,
        )
    grad = None
    if y_r.requires_grad:
        g = torch.Generator().manual_seed(0)
        weights = torch.randn(tuple(y_r.shape), generator=g).to(y_r.dtype)
        try:
            (grad,) = torch.autograd.grad((y_r * weights).sum(), x0, allow_unused=True)
        except Exception as e:  # noqa: BLE001 - every optimizer step needs this gradient
            raise DryRunError(
                f"the gradient of forward(x, p) with respect to x failed {where}:\n"
                f"{short_traceback(e)}",
                **info,
            ) from e
    if grad is None:
        raise DryRunError(
            f"the output of forward(x, p) does not depend differentiably on x {where}: use "
            "torch operations end to end on x (no .detach(), .numpy(), .item(), torch.no_grad() "
            "or in-place writes into it), or nefi cannot fit the field",
            **info,
        )
    warnings = []
    if not bool(torch.isfinite(grad).all()):
        warnings.append(
            f"the gradient of the forward with respect to x is not finite everywhere {where} "
            "(a sqrt, abs, pow or log at 0?); the fit may stall"
        )
    with torch.no_grad():
        lo, hi = float(y_r.min()), float(y_r.max())
    out = {
        **info,
        "shape": list(y.shape),
        "complex": bool(y.is_complex()),
        "range": [lo, hi],
        "seconds": round(seconds, 4),
        "warnings": warnings,
    }
    used = data_context.used_stats()
    if used:
        out["data_stats"] = [s["call"] for s in used]
    return out


def _apply_limits(limits: dict[str, Any]) -> None:
    """Lower this process's resource limits (POSIX); the address space only without CUDA."""
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return

    def lower(which: int, value: int) -> None:
        soft, hard = resource.getrlimit(which)
        new_hard = value if hard == resource.RLIM_INFINITY else min(hard, value)
        try:
            resource.setrlimit(which, (min(value, new_hard), new_hard))
        except (ValueError, OSError) as e:  # pragma: no cover - platform dependent
            log.warning("could not set resource limit %s: %s", which, e)

    cpu = limits.get("cpu_seconds")
    if cpu:
        lower(resource.RLIMIT_CPU, int(math.ceil(float(cpu))))
    fsize = limits.get("file_size_mb")
    if fsize:
        lower(resource.RLIMIT_FSIZE, int(float(fsize) * 2**20))
    lower(resource.RLIMIT_CORE, 0)
    mem = limits.get("memory_mb")
    if mem and not torch.cuda.is_available():
        lower(resource.RLIMIT_AS, int(float(mem) * 2**20))


def _peak_memory_mb(device: torch.device) -> float | None:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / 2**20
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(rss) / (2**20 if sys.platform == "darwin" else 2**10)
    except ImportError:  # pragma: no cover
        return None


def _real(t: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(t) if t.is_complex() else t


def _expand_mask(m: torch.Tensor, complex_data: bool) -> torch.Tensor:
    return m.unsqueeze(-1).expand(*m.shape, 2) if complex_data else m


def _downsample(xs: list[float], ys: list[float], n: int = 50) -> tuple[list[int], list[float]]:
    if not ys:
        return [], []
    idx = sorted(set(np.linspace(0, len(ys) - 1, min(n, len(ys))).astype(int).tolist()))
    return [int(xs[i]) for i in idx], [float(ys[i]) for i in idx]


def run_job(workdir: Path, job: Job) -> EvidencePacket:
    """Run one experiment and return its packet (the caller writes it).

    The task's measurement is the recording of :func:`nefi.scientist.mechanisms.data_stat` while
    the experiment runs (registered before the model file is imported)."""
    try:
        return _run_job(workdir, job)
    finally:
        data_context.clear_recording()


def _run_job(workdir: Path, job: Job) -> EvidencePacket:
    import nefi
    from nefi.auto import budget_steps
    from nefi.errors import ConfigError
    from nefi.measurement import Measurement
    from nefi.operators.function import FunctionOperator
    from nefi.utils.device import resolve_device
    from nefi.utils.seed import seed_everything

    (workdir / STATE_FILE).unlink(missing_ok=True)  # never leave the state of an earlier run
    seed_everything(job.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = resolve_device(job.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    task = Task.load(job.task_dir, hidden=False)
    if len(task.field_names) > 1:
        raise ConfigError("tasks with several unknown fields are not supported by the runner yet")
    source = (workdir / job.model_file).read_text()
    spec: ModelSpec = validate(source, model_id=job.model_id)
    data_context.set_recording(task.data.y, task.observed_mask(), device=device)
    module = load_module(source, filename=f"model_{job.model_id}.py", check=False)
    fwd = module.__dict__.get("forward")
    if not callable(fwd):
        raise ConfigError("the model file does not define a callable forward(x, p)")
    nuisance = NuisanceForward(fwd, spec.params)

    y = task.data.y
    complex_data = bool(y.is_complex())
    observed = task.observed_mask()
    holding = bool(job.holdout and task.holdout.active)
    hold = task.holdout_mask() if job.holdout else torch.zeros_like(observed)
    fit = observed & ~hold
    ref = data_noise(task)
    sigma, sigma_source, estimated, method = ref.sigma, ref.source, ref.estimated, ref.method
    shared = ref.map  # the shared reference of every χ on a task whose noise is not known
    noise = experiment_noise(spec.noise, task)
    signal_noise = isinstance(noise, dict)  # σ per entry: affine / poisson_gaussian
    weighted = signal_noise
    # A noise map that varies over the entries is the reference of the evidence, never a weight
    # of the fit: it is an upper bound where the data have fine structure, and weights from it
    # would under-fit exactly those regions. NOISE = "auto" ("gaussian", "robust") therefore
    # fits as nefi does everywhere, with its single global estimate of the noise level, and the
    # evidence reports the χ under that level beside the χ under the map.
    one_level = shared is not None and ref.per_entry and not signal_noise
    fit_sigma = global_sigma(task)[0] if one_level else sigma
    noise_params: dict[str, float] | None = None
    if signal_noise:
        noise_model = str(noise["kind"])
        noise_params = {k: float(v) for k, v in noise.items() if k != "kind"}
    else:
        noise_model = noise if isinstance(noise, str) else "gaussian"
    noise_std: Any = fit_sigma
    if signal_noise:  # the data term weights every entry by σ(|y|) of the data
        noise_std = torch.as_tensor(noise_sigma(noise, _real(y).double()), dtype=torch.float32)
    # the noise the model is fitted with differs from the shared map: its χ is reported separately
    report_own = shared is not None and not (
        noise in ("auto", "gaussian", "robust") and not ref.per_entry
    )
    own_sigma = float(noise) if (shared is not None and isinstance(noise, float)) else fit_sigma
    meas = Measurement(
        y.clone(),
        mask=fit.float(),
        noise_std=noise_std,
        meta={"noise_std_estimated": estimated, "noise_estimator": method},
    )
    op = FunctionOperator(
        nuisance,
        field=task.field_name,
        trainable=True,
        native_shape=task.shape,
        name=f"model_{job.model_id}",
    )
    options = read_options(workdir)
    task_budget = job.budget if job.budget is not None else task.budget
    if options.get("budget_override") and job.budget is not None:
        budget = job.budget  # polishing: the job budget replaces a BUDGET of the model file
    else:
        budget = effective_budget(task_budget, spec.budget, task.shape)

    t0 = time.perf_counter()
    problem = nefi.from_forward(
        op,
        meas,
        task.shape,
        extent=task.extent,
        prior=spec.prior,
        representation=spec.representation,
        noise="auto" if weighted else noise,
        field_name=task.field_name,
        budget=budget,
        name=f"{task.name}/{job.model_id}",
        device=job.device,
        seed=job.seed,
        discrepancy=False if weighted else "auto",
    )
    callbacks: list[Callback] = []
    auto = problem.meta.setdefault("auto", {})
    if weighted:
        weight_data_term(problem)
        callbacks.append(WeightedDiscrepancyStop(WEIGHTED_TAU))
    if one_level and noise in ("auto", "gaussian"):
        auto["noise"] = (f"{auto['noise']}; " if auto.get("noise") else "") + (
            f"fitted with one noise level (σ = {fit_sigma:.4g}, nefi's global estimate); χ, the "
            "structure score and the acceptance use the noise map of the data "
            f"({sigma_source}; χ under the one level: chi_*_own_noise)"
        )
    elif signal_noise:
        origin = "the model file" if isinstance(spec.noise, dict) else "the task (NOISE = auto)"
        auto["noise"] = (
            f"{noise_label(noise)} from {origin}: weighted least squares mean((y − pred)² / σ²), "
            "σ per entry from the data; "
            + (
                "χ, the structure score and the acceptance use the shared noise map of the data "
                "(χ under this NOISE: chi_*_own_noise)"
                if shared is not None
                else "χ uses σ of the final prediction"
            )
        )
    elif report_own:
        auto["noise"] = (f"{auto['noise']}; " if auto.get("noise") else "") + (
            f"fitted with NOISE = {noise_label(noise)}; χ, the structure score and the "
            "acceptance use the shared noise map of the data (χ under this NOISE: "
            "chi_*_own_noise)"
        )
    if weighted:
        auto["curriculum"] = (
            f"{auto.get('curriculum', '')}, weighted discrepancy stop (mean (residual / σ)² per "
            f"fitted entry <= {WEIGHTED_TAU**2:g} once annealed)"
        ).lstrip(", ")
    elif noise_model == "poisson":
        callbacks.append(PoissonDiscrepancyStop(POISSON_TAU))
        auto["curriculum"] = (
            f"{auto.get('curriculum', '')}, Poisson discrepancy stop (mean deviance per fitted "
            f"entry <= {POISSON_TAU**2:g} once annealed)"
        ).lstrip(", ")
    snapshot = None
    if isinstance(options.get("warm_start"), dict):  # after the weights: the same objective
        note, restored = warm_start(problem, nuisance, spec, options["warm_start"], task.field_name)
        auto["init"] = f"{auto['init']}; {note}" if auto.get("init") else note
        if restored:
            snapshot = (
                {k: v.detach().clone() for k, v in problem.field.state_dict().items()},
                {k: v.detach().clone() for k, v in nuisance.state_dict().items()},
            )
    setup_s = time.perf_counter() - t0
    result = nefi.invert(problem, device=job.device, seed=job.seed, callbacks=callbacks)
    if snapshot is not None and stopped_at_once(result) and not problem.postprocess:
        # the restored solution met the noise floor before any step: keep it as it was
        problem.field.load_state_dict(snapshot[0])
        nuisance.load_state_dict(snapshot[1])
        with torch.no_grad():
            raw_fields, pred_t = problem.evaluate(progress=1.0)
        result.fields = {k: v.detach().cpu() for k, v in raw_fields.items()}
        result.raw_fields = dict(result.fields)
        result.pred = pred_t.detach().cpu()
        auto["init"] += "; it met the noise floor at once and is kept unchanged"
    restored = [s for s in result.stage_results if s.get("best_restored")]
    if restored:  # an early stop returned to the best state it measured (not the last one)
        auto[BEST_STATE_DECISION] = "; ".join(best_state_note(s) for s in restored)

    # ---- evidence ---------------------------------------------------------------------------
    x = result.fields[task.field_name].detach().cpu()
    pred = result.pred.detach().cpu().double()
    y_r = _real(y).double()
    obs_r = _expand_mask(observed, complex_data)
    hold_r = _expand_mask(hold, complex_data)
    fit_r = obs_r & ~hold_r

    params = nuisance.estimates()
    dev = problem.device
    x_dev = x.to(dev, problem.dtype)
    fit_np = fit_r.numpy()

    def chi2(p_: torch.Tensor) -> float:
        p_ = p_.detach().cpu().double()
        if p_.shape != y_r.shape:
            return math.nan
        r = (y_r - p_)[fit_r]
        if shared is not None:  # the shared map of the evidence
            return float(torch.mean(r**2 / torch.as_tensor(shared)[fit_r] ** 2))
        if noise_model == "poisson":
            s2 = p_[fit_r].clamp_min(1e-6)
            return float(torch.mean(r**2 / s2))
        if signal_noise:
            s = sigma_map(noise_model, p_.numpy(), sigma, fit_np, noise_params=noise_params)[0]
            return float(torch.mean(r**2 / torch.as_tensor(s)[fit_r] ** 2))
        return float(torch.mean(r**2)) / sigma**2

    sensitivity: dict[str, float] = {}
    if spec.params:
        with torch.no_grad():
            base = chi2(_real(nuisance(x_dev)))
            for k, s in spec.params.items():
                v = params[k]
                step = 0.1 * abs(v) if abs(v) > 1e-12 else 0.05 * (s.max - s.min)
                vals = [min(max(v + d, s.min), s.max) for d in (step, -step)]
                c = [chi2(_real(nuisance(x_dev, {k: vv}))) for vv in vals]
                sensitivity[k] = (
                    0.5 * (c[0] + c[1]) / base - 1.0
                    if base > 0 and math.isfinite(base)
                    else math.nan
                )
    hist = result.history
    raw_loss = hist.get("data") or hist.get("data_loss", [])  # unweighted data term
    steps, curve = _downsample(hist.get("global_step", []), raw_loss)
    run = RunStats(
        steps=int(sum(int(s.get("steps", 0)) for s in result.stage_results)),
        seconds=float(result.timing.get("total_s", 0.0)),
        setup_seconds=float(setup_s),
        peak_mem_mb=_peak_memory_mb(device),
        stop=[str(s.get("stop")) for s in result.stage_results],
        loss_curve=curve,
        loss_steps=steps,
        device=str(result.extra.get("device", device)),
        budget_steps=int(budget_steps(budget, task.shape)),
        decisions={k: str(v) for k, v in (problem.meta.get("auto") or {}).items()},
    )
    slice_axis = None
    if holding and task.holdout.kind == "slices":
        slice_axis = int(task.holdout.axis) % y.ndim  # real-stacked parts are a trailing axis
    # statistics of the recording the model read (data_stat): each counts as a parameter
    stats_used = data_context.used_stats()
    stat_cover = data_context.holdout_coverage(stats_used, hold) if holding else None
    packet = compute_evidence(
        model_id=job.model_id,
        y=y_r,
        pred=pred,
        observed=obs_r,
        holdout=hold_r,
        sigma=own_sigma,
        sigma_source=sigma_source,
        noise_model=noise_model,
        noise_params=noise_params,
        sigma_data=sigma,
        holdout_kind=task.holdout.kind if holding else "none",
        slice_axis=slice_axis,
        params=params,
        param_sensitivity=sensitivity,
        params_at_bound=nuisance.at_bounds(),
        field=field_stats(x),
        run=run,
        n_params=spec.n_params + len(stats_used),
        recon=RECON_FILE,
        shared_sigma=shared,
        shared_source=sigma_source,
        report_own=report_own,
        data_stats=stats_used,
        data_stat_holdout_fraction=stat_cover,
    )

    # ---- outputs ----------------------------------------------------------------------------
    y_np, p_np = y_r.numpy(), pred.numpy()
    s_map = None
    if packet.ok:
        if shared is not None:
            s_map = shared
        else:
            s_map = sigma_map(noise_model, p_np, sigma, fit_np, noise_params=noise_params)[0]
        z = np.where(obs_r.numpy(), (y_np - p_np) / s_map, np.nan)
    else:
        z = None
    if shared is not None:  # the screen weighs the residual with the shared map
        per_entry = s_map is not None and ref.per_entry
    else:
        per_entry = s_map is not None and noise_model not in ("auto", "gaussian", "robust")
    np.savez_compressed(
        workdir / RECON_FILE,
        field=x.numpy(),
        prediction=p_np,
        data=y_np,
        residual=(y_np - p_np) if p_np.shape == y_np.shape else np.zeros(0),
        observed=obs_r.numpy(),
        holdout=hold_r.numpy(),
        fit=fit_r.numpy(),
        sigma=np.array(sigma),
        sigma_data=np.array(sigma),
        sigma_map=s_map if per_entry else np.zeros(0),
        noise_model=np.array(noise_model),
        noise_params=np.array(json.dumps(noise_params or {})),
        holdout_kind=np.array(packet.holdout_kind),
        slice_axis=np.array(-1 if slice_axis is None else slice_axis),
    )
    if packet.ok:
        save_state(workdir, problem, nuisance, spec, x)
    if job.figures and packet.ok and z is not None:
        curve_kind: str | None = None
        curve = None
        if noise_model == "poisson" and run.loss_curve:
            # the recorded data loss is the Poisson NLL mean(μ − y ln μ); minus its saturated
            # value mean(y − y ln y) and doubled it is the mean deviance per fitted entry
            yf = y_r[fit_r]
            saturated = float(torch.mean(yf - torch.xlogy(yf, yf))) if yf.numel() else 0.0
            curve, curve_kind = [2.0 * (v - saturated) for v in run.loss_curve], "deviance"
        elif weighted:  # the weighted data term is the mean (residual / σ)² itself
            curve, curve_kind = list(run.loss_curve), "chi2"
        try:
            packet.figures = _figures(
                workdir,
                y_np,
                p_np,
                z,
                x.numpy(),
                fit_np,
                hold_r.numpy(),
                complex_data,
                run,
                own_sigma if noise_model in ("auto", "gaussian") else None,
                title=f"{task.name} · {job.model_id}",
                normalized_curve=curve,
                curve_kind=curve_kind,
            )
        except Exception as e:  # noqa: BLE001 - figures are optional
            log.warning("figures failed: %s", e)
    return packet


def _figures(
    workdir: Path,
    y: np.ndarray,
    pred: np.ndarray,
    z: np.ndarray,
    x: np.ndarray,
    fit: np.ndarray,
    hold: np.ndarray,
    complex_data: bool,
    run: RunStats,
    sigma: float | None,
    title: str,
    normalized_curve: list[float] | None = None,
    curve_kind: str | None = None,
) -> dict[str, str]:
    show = (lambda a: a[..., 0]) if complex_data else (lambda a: a)  # real part
    out = {}
    plot_panel(workdir / FIGURE_FILES["panel"], show(y), show(pred), show(z), x, title=title)
    out["panel"] = FIGURE_FILES["panel"]
    plot_panel(workdir / FIGURE_FILES["panel_misfit"], show(y), show(pred), None, x, title=title)
    out["panel_misfit"] = FIGURE_FILES["panel_misfit"]
    plot_residual_spectrum(workdir / FIGURE_FILES["residual_spectrum"], z, fit)
    out["residual_spectrum"] = FIGURE_FILES["residual_spectrum"]
    if normalized_curve is not None and curve_kind == "deviance":  # NOISE = "poisson"
        curve, floor = normalized_curve, POISSON_TAU**2
        labels = {
            "loss_label": "mean Poisson deviance per fitted entry",
            "floor_label": "noise floor (deviance 1 per entry)",
        }
    elif normalized_curve is not None:  # a signal-dependent NOISE: mean (residual / σ)²
        curve, floor = normalized_curve, WEIGHTED_TAU**2
        labels = {
            "loss_label": "mean (residual / σ)² per fitted entry",
            "floor_label": "noise floor (1 per entry)",
        }
    else:
        curve, floor, labels = run.loss_curve, (sigma**2 if sigma else None), {}
    plot_fit_curve(
        workdir / FIGURE_FILES["fit_curve"],
        run.loss_steps,
        curve,
        floor,
        y,
        pred,
        fit,
        hold,
        **labels,
    )
    out["fit_curve"] = FIGURE_FILES["fit_curve"]
    return out


def _dry_run_main(workdir: Path, job: Job) -> int:
    """The dry run of a proposal: writes ``WORKDIR/dry_run.json`` (``ok``, ``error``, info)."""
    try:
        out: dict[str, Any] = {"ok": True, **dry_run_job(workdir, job)}
    except DryRunError as e:
        out = {"ok": False, "error": str(e), **e.info}
    except BaseException as e:  # noqa: BLE001 - every failure is reported to the agent
        out = {"ok": False, "error": short_traceback(e)}
    log.info("dry run of %s: %s", job.model_id, "ok" if out["ok"] else out["error"][:200])
    (workdir / DRY_RUN_FILE).write_text(json.dumps(out, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point: ``python -m nefi.scientist.runner WORKDIR``; always returns 0 after writing
    ``WORKDIR/evidence.json`` (``dry_run.json`` for a dry run; 2 only when WORKDIR itself is
    unusable)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        sys.stderr.write("usage: python -m nefi.scientist.runner WORKDIR\n")
        return 2
    workdir = Path(args[0]).resolve()
    try:
        job = Job.from_dict(json.loads((workdir / JOB_FILE).read_text()))
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"cannot read {workdir / JOB_FILE}: {e}\n")
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    _apply_limits(job.limits)
    if job.dry_run:
        return _dry_run_main(workdir, job)
    t0 = time.perf_counter()
    try:
        packet = run_job(workdir, job)
    except BaseException as e:  # noqa: BLE001 - every failure becomes evidence for the agent
        packet = EvidencePacket.failure(job.model_id, short_traceback(e))
    log.info(
        "experiment %s done in %.1f s: %s", job.model_id, time.perf_counter() - t0, packet.verdict
    )
    (workdir / EVIDENCE_FILE).write_text(packet.to_json())
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the sandbox
    raise SystemExit(main())
