"""``python -m nefi.scientist.runner WORKDIR``: one experiment with one model file.

The sandbox (:func:`nefi.scientist.sandbox.run`) starts this module in a fresh process. It reads
``WORKDIR/job.json`` and ``WORKDIR/model.py`` and

1. applies its resource limits, loads the public part of the task (never ``hidden.*``) and the
   model file (validated again, executed with restricted builtins);
2. builds ``Measurement(y, mask = observed & ~holdout, noise_std = σ)`` with σ known or estimated
   from all observed entries, wraps ``forward(x, p)`` and its bounded parameters in
   ``FunctionOperator(NuisanceForward(...), trainable=True)`` and calls
   :func:`nefi.from_forward` with the model's prior, noise model, representation and budget
   (the model budget can only lower the task budget);
3. inverts (CUDA when available, else CPU; seeded and deterministic for a seed). The noise floor
   ends the fit once annealing has finished: nefi's Gaussian rule ``RMSE ≤ τ σ`` for
   ``NOISE = "auto"`` and, for ``NOISE = "poisson"``, :class:`PoissonDiscrepancyStop` (mean
   Poisson deviance per fitted entry ``≤ τ²``), both with ``τ = 1``;
4. writes ``evidence.json`` (:class:`~nefi.scientist.evidence.EvidencePacket`), ``recon.npz``
   (field, prediction, data, residual, masks) and the figures ``panel.png``,
   ``panel_misfit.png``, ``residual_spectrum.png`` and ``fit_curve.png`` (for Poisson data the
   fit curve is the mean deviance per fitted entry, whose noise floor is 1).

It always exits 0: any exception is written to ``evidence.json["error"]`` with a short traceback
of the model-file frames, so the agent can fix its model.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..solve.callbacks import Callback
from .evidence import (
    EvidencePacket,
    RunStats,
    compute_evidence,
    field_stats,
    plot_fit_curve,
    plot_panel,
    plot_residual_spectrum,
)
from .model_spec import ModelSpec, NuisanceForward, load_module, validate
from .sandbox import EVIDENCE_FILE, FIGURE_FILES, JOB_FILE, RECON_FILE, Job
from .task import Task

log = logging.getLogger("nefi.scientist")

#: noise-floor factor ``τ`` of the Poisson discrepancy stop (nefi's Gaussian rule uses τ = 1 too)
POISSON_TAU = 1.0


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
            if Path(f.filename).name.startswith("model_")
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
    """Run one experiment and return its packet (the caller writes it)."""
    import nefi
    from nefi.auto import budget_steps, estimate_noise
    from nefi.errors import ConfigError
    from nefi.measurement import Measurement
    from nefi.operators.function import FunctionOperator
    from nefi.utils.device import resolve_device
    from nefi.utils.seed import seed_everything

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
    module = load_module(source, filename=f"model_{job.model_id}.py", check=False)
    fwd = module.__dict__.get("forward")
    if not callable(fwd):
        raise ConfigError("the model file does not define a callable forward(x, p)")
    nuisance = NuisanceForward(fwd, spec.params)

    y = task.data.y
    complex_data = bool(y.is_complex())
    observed = task.observed_mask()
    hold = task.holdout_mask() if job.holdout else torch.zeros_like(observed)
    fit = observed & ~hold
    if task.data.noise_std is not None:
        sigma, sigma_source, estimated, method = task.data.noise_std, "known", False, "known"
    else:
        probe = Measurement(y.clone(), mask=observed.float())
        sigma = float(estimate_noise(probe, store=True))
        method = str(probe.meta.get("noise_estimator", "auto"))
        sigma_source, estimated = f"estimated ({method})", True
    meas = Measurement(
        y.clone(),
        mask=fit.float(),
        noise_std=sigma,
        meta={"noise_std_estimated": estimated, "noise_estimator": method},
    )
    op = FunctionOperator(
        nuisance,
        field=task.field_name,
        trainable=True,
        native_shape=task.shape,
        name=f"model_{job.model_id}",
    )
    task_budget = job.budget if job.budget is not None else task.budget
    budget = effective_budget(task_budget, spec.budget, task.shape)

    t0 = time.perf_counter()
    problem = nefi.from_forward(
        op,
        meas,
        task.shape,
        extent=task.extent,
        prior=spec.prior,
        representation=spec.representation,
        noise=spec.noise,
        field_name=task.field_name,
        budget=budget,
        name=f"{task.name}/{job.model_id}",
        device=job.device,
        seed=job.seed,
    )
    setup_s = time.perf_counter() - t0
    noise_model = spec.noise if isinstance(spec.noise, str) else "gaussian"
    callbacks: list[Callback] = []
    if noise_model == "poisson":
        callbacks.append(PoissonDiscrepancyStop(POISSON_TAU))
        auto = problem.meta.setdefault("auto", {})
        auto["curriculum"] = (
            f"{auto.get('curriculum', '')}, Poisson discrepancy stop (mean deviance per fitted "
            f"entry <= {POISSON_TAU**2:g} once annealed)"
        ).lstrip(", ")
    result = nefi.invert(problem, device=job.device, seed=job.seed, callbacks=callbacks)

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

    def chi2(p_: torch.Tensor) -> float:
        p_ = p_.detach().cpu().double()
        if p_.shape != y_r.shape:
            return math.nan
        r = (y_r - p_)[fit_r]
        if noise_model == "poisson":
            s2 = p_[fit_r].clamp_min(1e-6)
            return float(torch.mean(r**2 / s2))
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
    packet = compute_evidence(
        model_id=job.model_id,
        y=y_r,
        pred=pred,
        observed=obs_r,
        holdout=hold_r,
        sigma=sigma,
        sigma_source=sigma_source,
        noise_model=noise_model,
        params=params,
        param_sensitivity=sensitivity,
        params_at_bound=nuisance.at_bounds(),
        field=field_stats(x),
        run=run,
        n_params=spec.n_params,
        recon=RECON_FILE,
    )

    # ---- outputs ----------------------------------------------------------------------------
    y_np, p_np = y_r.numpy(), pred.numpy()
    if packet.ok:
        if noise_model == "poisson":
            level = float(np.mean(np.abs(p_np[fit_r.numpy()]))) if bool(fit_r.any()) else 1.0
            s_map = np.sqrt(np.maximum(p_np, max(1e-6, 1e-3 * level)))
        else:
            s_map = np.full(y_np.shape, sigma)
        z = np.where(obs_r.numpy(), (y_np - p_np) / s_map, np.nan)
    else:
        z = None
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
        noise_model=np.array(noise_model),
    )
    if job.figures and packet.ok and z is not None:
        deviance = None
        if noise_model == "poisson" and run.loss_curve:
            # the recorded data loss is the Poisson NLL mean(μ − y ln μ); minus its saturated
            # value mean(y − y ln y) and doubled it is the mean deviance per fitted entry
            yf = y_r[fit_r]
            saturated = float(torch.mean(yf - torch.xlogy(yf, yf))) if yf.numel() else 0.0
            deviance = [2.0 * (v - saturated) for v in run.loss_curve]
        try:
            packet.figures = _figures(
                workdir,
                y_np,
                p_np,
                z,
                x.numpy(),
                fit_r.numpy(),
                hold_r.numpy(),
                complex_data,
                run,
                sigma if noise_model in ("auto", "gaussian") else None,
                title=f"{task.name} · {job.model_id}",
                deviance_curve=deviance,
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
    deviance_curve: list[float] | None = None,
) -> dict[str, str]:
    show = (lambda a: a[..., 0]) if complex_data else (lambda a: a)  # real part
    out = {}
    plot_panel(workdir / FIGURE_FILES["panel"], show(y), show(pred), show(z), x, title=title)
    out["panel"] = FIGURE_FILES["panel"]
    plot_panel(workdir / FIGURE_FILES["panel_misfit"], show(y), show(pred), None, x, title=title)
    out["panel_misfit"] = FIGURE_FILES["panel_misfit"]
    plot_residual_spectrum(workdir / FIGURE_FILES["residual_spectrum"], z, fit)
    out["residual_spectrum"] = FIGURE_FILES["residual_spectrum"]
    if deviance_curve is not None:  # NOISE = "poisson": deviance per entry, noise floor 1
        curve, floor = deviance_curve, POISSON_TAU**2
        labels = {
            "loss_label": "mean Poisson deviance per fitted entry",
            "floor_label": "noise floor (deviance 1 per entry)",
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


def main(argv: list[str] | None = None) -> int:
    """Entry point: ``python -m nefi.scientist.runner WORKDIR``; always returns 0 after writing
    ``WORKDIR/evidence.json`` (2 only when WORKDIR itself is unusable)."""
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
