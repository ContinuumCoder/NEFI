"""Published human methods: fixed benchmark conditions of the real-instrument tasks.

The ``reference`` model of a real task is hand-built (tuned over many variants against the
recording). The conditions here are what a practitioner does with the provided data: methods as
published, run as they are and never tuned against the dataset's labels.

=================  =========================================================================
condition          method
=================  =========================================================================
``fbp``            fan-beam filtered back-projection (ramp filter) of the log-transformed data,
                   nominal geometry (Kak & Slaney 1988, §3.4.2), as the datasets' own scripts
``tikhonov``       Tikhonov-regularized least squares on the log-transformed data, nominal
                   projector, α = 10 and conjugate gradients with MATLAB ``pcg`` defaults, as
                   the datasets' Tikhonov scripts (Hämäläinen et al. 2015; Bubba et al. 2016)
``tv_nominal``     non-negative TV-regularized least squares on the log-transformed data,
                   nominal projector, no calibration (Rudin, Osher & Fatemi 1992; Sidky & Pan
                   2008), Chambolle–Pock iterations, the TV weight by cross-validation inside
                   the fitted projections
``nefty_app_h``    the NeFTY App. H thermography model as published: offset + gain × the heat
                   solver's front face for a uniform flash, a Robin back face and zero-flux
                   in-plane boundaries (a model file, inverted by nefi like an agent's model)
``ppt``            pulsed phase thermography (Maldague, Galmiche & Ziadi 2002;
                   Ibarra-Castanedo & Maldague 2004)
``tsr``            thermographic signal reconstruction (Shepard et al. 2002; Shepard & Beemer
                   2015)
=================  =========================================================================

Every method sees only the fitted entries of the task (the hold-out never enters), so it is
scored exactly like an agent's model: the task's dataset-label metrics and, where the method
predicts the data (all CT methods through the nominal projector, the App. H model), the same
hold-out χ, i.e. the prediction of the held-out projections or frames. ``ppt`` and ``tsr``
produce a defect mask and depths but no prediction of the frames, so they have no χ; their
mask and depths are lifted to a diffusivity volume
(:func:`~nefi.baselines.thermography.depth_to_alpha_volume`) that the task's 2-D defect metric
projects back to exactly that mask.

:func:`run_human_baseline` writes ``OUT/task/`` (the public files) and ``OUT/experiment/`` with
``evidence.json``, ``recon.npz`` (the runner's keys) and ``method.json`` (the definition, the
citation and every value the method chose), so :func:`~.evaluate.evaluate` scores the directory
like any experiment::

    from nefi.scientist.bench.human import run_human_baseline
    packet = run_human_baseline("tv_nominal", task, "runs/bench/microct_walnut/tv_nominal/seed0")
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...errors import ConfigError
from ..evidence import EvidencePacket, RunStats, compute_evidence, field_stats
from ..sandbox import EVIDENCE_FILE, RECON_FILE
from ..task import Task

#: file with the definition, citation and chosen values of a human baseline run
METHOD_FILE = "method.json"
#: version of the human-baseline implementations (a stored run of another version is redone)
HUMAN_VERSION = 1


@dataclass(frozen=True)
class HumanBaseline:
    """A published method run as a fixed condition.

    Attributes:
        name: condition name.
        family: ``"ct"`` or ``"thermography"`` (the tasks it applies to, :data:`TASK_FAMILIES`).
        kind: ``"model"`` (a model file inverted by nefi through the runner) or ``"direct"``
            (a classical algorithm run in this process).
        definition: the method in one line.
        citation: where it is published.
    """

    name: str
    family: str
    kind: str
    definition: str
    citation: str


HUMAN_BASELINES: dict[str, HumanBaseline] = {
    b.name: b
    for b in (
        HumanBaseline(
            "fbp",
            "ct",
            "direct",
            "fan-beam filtered back-projection (ramp filter, flat detector) of the "
            "log-transformed data with the nominal geometry, from the fitted projections with "
            "trapezoidal angular weights; prediction: the nominal projector",
            "Kak & Slaney 1988, Principles of Computerized Tomographic Imaging, §3.4.2; the "
            "datasets' FBP scripts (Hämäläinen et al. 2015, arXiv:1502.04064; Bubba et al. "
            "2016, arXiv:1609.07299)",
        ),
        HumanBaseline(
            "tikhonov",
            "ct",
            "direct",
            "Tikhonov-regularized least squares (AᵀA + αI) μ = Aᵀm with α = 10, conjugate "
            "gradients from zero with MATLAB pcg defaults (at most 20 iterations, tolerance "
            "1e-6), nominal projector, log-transformed data",
            "Tikhonov 1963; the datasets' scripts example.m (walnut, Hämäläinen et al. 2015) "
            "and Lotus_Tikhonov.m (Bubba et al. 2016)",
        ),
        HumanBaseline(
            "tv_nominal",
            "ct",
            "direct",
            "non-negative TV-regularized least squares ½‖Aμ − m‖² + λ TV(μ), nominal "
            "projector, log-transformed data, no calibration, Chambolle–Pock iterations; λ by "
            "hold-out cross-validation inside the fitted projections",
            "Rudin, Osher & Fatemi 1992; Sidky & Pan 2008; Chambolle & Pock 2011; Sidky, "
            "Jørgensen & Pan 2012",
        ),
        HumanBaseline(
            "nefty_app_h",
            "thermography",
            "model",
            "NeFTY App. H as published: raw counts = offset + gain × the heat solver's "
            "front-face temperature for a uniform front-face flash, a convective (Robin) back "
            "face and zero-flux in-plane boundaries; neural field inverted by nefi",
            "NeFTY, arXiv:2603.11045, App. A.5 and H",
        ),
        HumanBaseline(
            "ppt",
            "thermography",
            "direct",
            "pulsed phase thermography: per-pixel DFT phase of the fitted frames (linearly "
            "interpolated onto a 1-s grid), phase contrast against the median pixel at "
            "0.01–0.5 Hz, depth 1.82·sqrt(α / (π f_peak)), mask |contrast − median| > 2 "
            "robust σ",
            "Maldague, Galmiche & Ziadi 2002; Ibarra-Castanedo & Maldague 2004 (as in NeFTY "
            "App. F.4)",
        ),
        HumanBaseline(
            "tsr",
            "thermography",
            "direct",
            "thermographic signal reconstruction: 5th-order polynomial of log rise against "
            "log t per pixel over the fitted frames from 1 s on (the frame of the flash is "
            "left out: the method assumes times well after the flash), the rise above an "
            "ambient level fitted with the semi-infinite law c + A t^-1/2 up to 15 s (the data "
            "hold no pre-flash frame), depth 1.8·sqrt(α t_peak) at the peak of the second "
            "log-derivative, mask |peak − median| > 2 robust σ",
            "Shepard et al. 2002; Shepard & Beemer 2015 (as in NeFTY App. F.4)",
        ),
    )
}
#: the human baselines of each benchmark task (by family)
TASK_FAMILIES: dict[str, str] = {
    "real_walnut_ct": "ct",
    "real_lotus_ct": "ct",
    "real_pvc_thermography": "thermography",
}
#: settings of the CT methods: the Tikhonov values of the datasets' scripts; the TV solver and
#: its cross-validation (``tv_grid``: lowest and highest log10 of the TV weight relative to its
#: data-derived scale and the step; every ``tv_cv_every``-th fitted projection validates)
HUMAN_CT: dict[str, Any] = {
    "fbp_filter": "ramp",
    "tikhonov_alpha": 10.0,
    "tikhonov_maxit": 20,
    "tikhonov_tol": 1e-6,
    "tv_iters": 1000,
    "tv_cv_iters": 200,
    "tv_cv_every": 5,
    "tv_grid": (-2.0, 3.0, 0.5),
    "norm_iters": 20,
}
#: settings of the thermography methods (NeFTY App. F.4 conventions)
HUMAN_THERMO: dict[str, Any] = {
    "ppt_dt_s": 1.0,
    "ppt_freq_range_hz": (0.01, 0.5),
    "tsr_order": 5,
    "tsr_skip_s": 0.5,  # frames earlier than this after the first post-flash frame are left out
    "tsr_semi_infinite_s": 15.0,
    "mask_k": 2.0,
    "alpha_contrast": 50.0,  # defect diffusivity = bulk / 50 in the lifted volume (App. H.2)
    "defect_thickness": 0.15,  # of the plate thickness, as depth_to_alpha_volume
}


def human_baselines_for(task_name: str) -> tuple[str, ...]:
    """The human-baseline conditions that apply to benchmark task ``task_name`` (empty for the
    simulated tasks).

    Example::

        human_baselines_for("real_walnut_ct")      # ('fbp', 'tikhonov', 'tv_nominal')
    """
    family = TASK_FAMILIES.get(str(task_name))
    return tuple(n for n, b in HUMAN_BASELINES.items() if b.family == family) if family else ()


def human_source(name: str, task: Any) -> str:
    """The model file of a ``"model"``-kind human baseline (``nefty_app_h``: the task's
    ``hidden.extra["app_h_source"]``)."""
    if name != "nefty_app_h":
        raise ConfigError(f"{name!r} is not a model-file baseline")
    extra = getattr(task, "hidden_extra", None)
    if extra is None:
        extra = {} if getattr(task, "hidden", None) is None else task.hidden.extra
    src = extra.get("app_h_source")
    if not src:
        raise ConfigError("the task has no NeFTY App. H model (hidden.extra['app_h_source'])")
    return str(src)


# =============================================================================================
# shared helpers
# =============================================================================================
def _device(device: str | torch.device) -> torch.device:
    from ...utils.device import resolve_device

    return resolve_device(device)


def _whole_slices(fit: torch.Tensor) -> list[int]:
    """Indices along axis 0 whose entries are all fitted (the hold-out removes whole slices)."""
    return [k for k in range(int(fit.shape[0])) if bool(fit[k].all())]


def _evidence_args(task: Task) -> dict[str, Any]:
    """The masks and the data's own noise reference (σ and, when the noise is not known, the
    shared noise map), exactly as the runner computes them."""
    from ..runner import data_noise

    ref = data_noise(task)
    holding = task.holdout.active
    slice_axis = (
        int(task.holdout.axis) % task.data.y.ndim if task.holdout.kind == "slices" else None
    )
    return {
        "observed": task.observed_mask(),
        "holdout": task.holdout_mask(),
        "sigma": ref.sigma,
        "sigma_source": ref.source,
        "sigma_data": ref.sigma,
        "holdout_kind": task.holdout.kind if holding else "none",
        "slice_axis": slice_axis if holding else None,
        "shared_sigma": ref.map,
    }


def _write(
    exp: Path,
    packet: EvidencePacket,
    task: Task,
    field: np.ndarray,
    prediction: np.ndarray | None,
    method: dict[str, Any],
    **arrays: np.ndarray,
) -> None:
    """``evidence.json``, ``recon.npz`` (the runner's keys) and ``method.json``."""
    exp.mkdir(parents=True, exist_ok=True)
    y = task.data.y.double().numpy()
    obs = task.observed_mask().numpy()
    hold = task.holdout_mask().numpy()
    pred = np.zeros(0) if prediction is None else np.asarray(prediction, dtype=np.float64)
    np.savez_compressed(
        exp / RECON_FILE,
        field=np.asarray(field, dtype=np.float32),
        prediction=pred,
        data=y,
        residual=(y - pred) if pred.shape == y.shape else np.zeros(0),
        observed=obs,
        holdout=hold,
        fit=obs & ~hold,
        sigma=np.array(packet.sigma_data if packet.sigma_data is not None else math.nan),
        sigma_data=np.array(packet.sigma_data if packet.sigma_data is not None else math.nan),
        sigma_map=np.zeros(0),
        noise_model=np.array(packet.noise_model),
        noise_params=np.array("{}"),
        holdout_kind=np.array(packet.holdout_kind),
        slice_axis=np.array(-1 if packet.slice_axis is None else packet.slice_axis),
        **arrays,
    )
    packet.recon = RECON_FILE
    (exp / EVIDENCE_FILE).write_text(packet.to_json())
    (exp / METHOD_FILE).write_text(json.dumps(method, indent=1, ensure_ascii=False, default=str))


def _stored(exp: Path, name: str) -> EvidencePacket | None:
    try:
        meta = json.loads((exp / METHOD_FILE).read_text())
        if meta.get("condition") != name or int(meta.get("version", -1)) != HUMAN_VERSION:
            return None
        packet = EvidencePacket.load(exp / EVIDENCE_FILE)
    except (OSError, ValueError, KeyError):
        return None
    if packet.recon:
        packet.recon = str((exp / packet.recon).resolve())
    return packet


def _method_record(name: str, task: Task, values: Mapping[str, Any]) -> dict[str, Any]:
    b = HUMAN_BASELINES[name]
    return {
        "condition": name,
        "version": HUMAN_VERSION,
        "family": b.family,
        "definition": b.definition,
        "citation": b.citation,
        "task": task.name,
        "values": dict(values),
    }


# =============================================================================================
# CT: FBP, Tikhonov, TV
# =============================================================================================
def _ct_readings(task: Task) -> bool:
    """True when the data are raw detector readings (log-transformed first), False for
    projections the scanner software exported as line integrals. A task states it in
    ``hidden.extra["ct_data"]`` (``"readings"`` / ``"projections"``, what its brief says);
    otherwise readings are told by their level (a median above 50)."""
    flag = None if task.hidden is None else task.hidden.extra.get("ct_data")
    if flag in ("readings", "projections"):
        return flag == "readings"
    return float(task.data.y.median()) > 50.0


@dataclass
class CTSetup:
    """A real CT task as the practitioner's methods see it."""

    n: int
    pixel: float
    angles_deg: list[float]
    fod: float
    fdd: float
    n_det: int
    pitch: float
    m: torch.Tensor  # (views, n_det) log-transformed data (line integrals)
    i0: float | torch.Tensor | None  # the reading taken as unattenuated (readings only)
    fit_views: list[int]
    device: torch.device

    def operator(self, views: list[int] | None = None):
        """The nominal fan-beam projector of the brief for ``views`` (default: all)."""
        from ...domain import Domain
        from ...physics.fanbeam import FanBeamOperator

        idx = list(range(len(self.angles_deg))) if views is None else list(views)
        return FanBeamOperator(
            Domain.from_spacing((self.n, self.n), self.pixel),
            angles_deg=[self.angles_deg[v] for v in idx],
            fod=self.fod,
            fdd=self.fdd,
            n_det=self.n_det,
            det_pitch=self.pitch,
        ).to(self.device)

    def data(self, views: list[int]) -> torch.Tensor:
        return self.m[views].to(self.device, torch.float32)

    def predict(self, mu: torch.Tensor) -> np.ndarray:
        """The data the reconstruction predicts for every projection (readings through
        ``I0 · exp(−A μ)``, exported projections as ``A μ``)."""
        with torch.no_grad():
            line = self.operator()({"mu": mu.to(self.device, torch.float32)}).double().cpu()
        return (self.i0 * torch.exp(-line) if self.i0 is not None else line).numpy()


def ct_setup(task: Task, device: str | torch.device = "auto") -> CTSetup:
    """The geometry of the brief (``task.data.known``) and the log-transformed data: readings
    become ``m = log(I0 / reading)`` with ``I0`` the largest fitted reading (the walnut dataset's
    own convention: the maximum reading as the open beam, no dark correction); exported
    projections are used as they are.

    With the environment variable ``NEFI_CT_OPEN_BEAM=per_view`` the open beam of readings is
    read for every projection from the measurement itself: the mean of the four detector bins at
    each end of the row, beside the object's shadow (``I0`` then has the shape ``(views, 1)``).
    This is the per-recording reading of the source intensity that the transfer test applies to
    every method on raw-intensity CT."""
    k = task.data.known
    need = ("grid", "pixel_mm", "angles_deg", "fod_mm", "fdd_mm", "n_bins", "bin_pitch_mm")
    missing = [key for key in need if key not in k]
    if missing:
        raise ConfigError(f"task {task.name!r} lacks the CT constants {missing} of the brief")
    y = task.data.y.double()
    fit = task.fit_mask()
    if task.data.y.ndim != 2:
        raise ConfigError(f"a CT task has (views, bins) data, got {tuple(y.shape)}")
    fit_views = _whole_slices(fit)
    if len(fit_views) < 2:
        raise ConfigError("the CT methods need at least two fully fitted projections")
    if _ct_readings(task) and os.environ.get("NEFI_CT_OPEN_BEAM", "max") == "per_view":
        i0 = torch.cat([y[:, :4], y[:, -4:]], dim=1).mean(dim=1, keepdim=True)
        m = torch.log(i0 / y.clamp_min(1e-6))
    elif _ct_readings(task):
        i0 = float(y[fit].max())
        m = torch.log(i0 / y.clamp_min(1e-6))
    else:
        i0, m = None, y.clone()
    return CTSetup(
        n=int(k["grid"][0]),
        pixel=float(k["pixel_mm"]),
        angles_deg=[float(a) for a in k["angles_deg"]],
        fod=float(k["fod_mm"]),
        fdd=float(k["fdd_mm"]),
        n_det=int(k["n_bins"]),
        pitch=float(k["bin_pitch_mm"]),
        m=m,
        i0=i0,
        fit_views=fit_views,
        device=_device(device),
    )


def ct_predict_at(
    task: Task, field: Any, angles_deg: Any, device: str | torch.device = "auto"
) -> np.ndarray:
    """What a reconstruction predicts for projections at ``angles_deg`` (degrees, projector
    convention) through the nominal projector of the brief: readings as ``I0 · exp(−A μ)``
    with the task's ``I0`` (:func:`ct_setup`), exported projections as ``A μ``. The transfer
    test's prediction of views a method never saw.

    Example::

        pred = ct_predict_at(task, recon["field"], [-1.0 - 3.0 * k for k in range(120)])
    """
    setup = ct_setup(task, device)
    setup.angles_deg = [float(a) for a in angles_deg]
    mu = torch.as_tensor(np.asarray(field, dtype=np.float32))
    return setup.predict(mu)


def angular_weights(angles_rad: Any) -> np.ndarray:
    """Trapezoidal weights of view angles on a full turn: half the angular distance to the two
    neighbouring views (sum 2π); equal to 2π / V for an evenly spaced scan.

    Example::

        angular_weights(np.deg2rad([0, 90, 180, 270]))     # [π/2, π/2, π/2, π/2]
    """
    a = np.mod(np.asarray(angles_rad, dtype=np.float64), 2.0 * math.pi)
    order = np.argsort(a)
    s = a[order]
    gaps = np.diff(np.concatenate([s, s[:1] + 2.0 * math.pi]))  # gap after each sorted view
    w_sorted = 0.5 * (gaps + np.roll(gaps, 1))
    w = np.empty_like(w_sorted)
    w[order] = w_sorted
    return w


def ct_fbp(setup: CTSetup, views: list[int], filter: str = "ramp") -> torch.Tensor:
    """Filtered back-projection (:func:`nefi.physics.fanbeam.fbp`, nominal geometry) of the
    projections ``views``, each weighted by its share of the turn (:func:`angular_weights`)."""
    from ...domain import Domain
    from ...physics.fanbeam import fbp

    theta = np.deg2rad([setup.angles_deg[v] for v in views])
    scale = angular_weights(theta) * len(views) / (2.0 * math.pi)
    sino = (
        setup.data(views)
        * torch.as_tensor(scale, dtype=torch.float32, device=setup.device)[:, None]
    )
    dom = Domain.from_spacing((setup.n, setup.n), setup.pixel)
    with torch.no_grad():
        return fbp(
            sino,
            torch.as_tensor(theta),
            dom,
            setup.fod,
            setup.fdd,
            setup.pitch,
            filter=filter,
        )


def operator_norm2(op: Any, n: int, device: torch.device, iters: int = 20) -> float:
    """Largest eigenvalue of ``AᵀA`` (power iteration from a fixed random start)."""
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(n, n, generator=gen).to(device)
    lam = 1.0
    for _ in range(int(iters)):
        x = x / x.norm().clamp_min(1e-30)
        with torch.no_grad():
            ax = op({"mu": x})
        z = op.adjoint(ax)
        lam = float((x * z).sum())
        x = z
    return max(lam, 1e-30)


def cg_tikhonov(
    op: Any, m: torch.Tensor, alpha: float, maxit: int = 20, tol: float = 1e-6
) -> tuple[torch.Tensor, int, float]:
    """``(AᵀA + αI) x = Aᵀm`` by conjugate gradients from ``x = 0`` (MATLAB ``pcg`` semantics:
    stop when ``‖b − Mx‖ ≤ tol ‖b‖`` or after ``maxit`` iterations). Returns ``(x, iterations,
    relative residual)``."""
    b = op.adjoint(m)
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = float((r * r).sum())
    bnorm = math.sqrt(float((b * b).sum())) or 1.0
    it = 0
    while it < int(maxit):
        it += 1
        with torch.no_grad():
            ap = op.adjoint(op({"mu": p})) + float(alpha) * p
        a = rs / max(float((p * ap).sum()), 1e-300)
        x = x + a * p
        r = r - a * ap
        rs_new = float((r * r).sum())
        if math.sqrt(rs_new) <= float(tol) * bnorm:
            rs = rs_new
            break
        p = r + (rs_new / max(rs, 1e-300)) * p
        rs = rs_new
    return x, it, math.sqrt(rs) / bnorm


def _grad(x: torch.Tensor) -> torch.Tensor:
    """Forward differences ``(2, n0, n1)`` (zero across the last row / column)."""
    g = torch.zeros((2, *x.shape), device=x.device, dtype=x.dtype)
    g[0, :-1] = x[1:] - x[:-1]
    g[1, :, :-1] = x[:, 1:] - x[:, :-1]
    return g


def _div(q: torch.Tensor) -> torch.Tensor:
    """Discrete divergence, ``−∇ᵀ`` of :func:`_grad`."""
    d = torch.zeros_like(q[0])
    d[:-1] += q[0, :-1]
    d[1:] -= q[0, :-1]
    d[:, :-1] += q[1, :, :-1]
    d[:, 1:] -= q[1, :, :-1]
    return d


def tv_pdhg(
    op: Any,
    m: torch.Tensor,
    lam: float,
    iters: int,
    *,
    norm2: float,
    x0: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """``min_{x ≥ 0} ½‖Ax − m‖² + lam Σ|∇x|`` (isotropic TV) by the primal-dual algorithm of
    Chambolle & Pock (2011) with ``K = (A, s∇)``, ``s = ‖A‖ / √8`` and ``τ = σ = 0.99 / ‖K‖``.

    Returns the image and the dual state (for warm starts along a path of ``lam``)."""
    norm = math.sqrt(norm2)
    s = norm / math.sqrt(8.0)
    step = 0.99 / (math.sqrt(2.0) * norm)
    radius = float(lam) / s
    x = x0.clone()
    xbar = x.clone()
    if state is None:
        p = torch.zeros_like(m)
        q = torch.zeros((2, *x.shape), device=x.device, dtype=x.dtype)
    else:
        p, q = state[0].clone(), state[1].clone()
    for _ in range(int(iters)):
        with torch.no_grad():
            p = (p + step * (op({"mu": xbar}) - m)) / (1.0 + step)
            q = q + step * s * _grad(xbar)
            q = q / (torch.sqrt(q[0] ** 2 + q[1] ** 2).clamp_min(radius) / radius)[None]
        at_p = op.adjoint(p)
        with torch.no_grad():
            x_new = (x - step * (at_p - s * _div(q))).clamp_min(0.0)
            xbar = 2.0 * x_new - x
            x = x_new
    return x, (p, q)


def _tv_scale(setup: CTSetup, views: list[int], fbp_image: torch.Tensor) -> float:
    """Data-derived scale of the TV weight (mean form): half the noise variance of the data in
    log units over the mean gradient magnitude of the back-projection."""
    from ...auto import estimate_noise
    from ...measurement import Measurement

    m = setup.m[views].double()
    sigma = float(estimate_noise(Measurement(m.clone()), store=False))
    g = _grad(fbp_image.double().cpu())
    mean_grad = float(torch.sqrt(g[0] ** 2 + g[1] ** 2).mean())
    return 0.5 * sigma**2 / max(mean_grad, 1e-12)


def ct_tv(setup: CTSetup, cfg: Mapping[str, Any] | None = None) -> tuple[torch.Tensor, dict]:
    """The ``tv_nominal`` reconstruction from the fitted projections: the TV weight (mean form
    ``½ mean(r²) + λ mean|∇μ|``) by hold-out cross-validation inside the fitted projections
    (every ``tv_cv_every``-th validates; a path from strong to weak weights, warm-started),
    then the full solve on all fitted projections."""
    c = {**HUMAN_CT, **dict(cfg or {})}
    fit = list(setup.fit_views)
    every = int(c["tv_cv_every"])
    val = fit[every // 2 :: every]
    val_set = set(val)
    train = [v for v in fit if v not in val_set]
    pix = setup.n * setup.n

    def solve(views, lam_mean, iters, x0, state=None, norm2=None):
        op = setup.operator(views)
        if norm2 is None:
            norm2 = operator_norm2(op, setup.n, setup.device, int(c["norm_iters"]))
        lam_sum = lam_mean * (len(views) * setup.n_det) / pix
        x, st = tv_pdhg(op, setup.data(views), lam_sum, iters, norm2=norm2, x0=x0, state=state)
        return x, st, norm2

    x0 = ct_fbp(setup, train, c["fbp_filter"]).clamp_min(0.0).float()
    scale = _tv_scale(setup, train, x0)
    lo, hi, step = (float(v) for v in c["tv_grid"])
    exps = np.arange(hi, lo - 1e-9, -step)  # strong to weak regularization
    op_val = setup.operator(val)
    m_val = setup.data(val)
    errors: list[tuple[float, float]] = []
    x, state, norm2 = x0, None, None
    for e in exps:
        lam = scale * 10.0 ** float(e)
        x, state, norm2 = solve(train, lam, int(c["tv_cv_iters"]), x, state, norm2)
        with torch.no_grad():
            err = float(((op_val({"mu": x}) - m_val) ** 2).mean())
        errors.append((lam, err))
    best_lam, best_err = min(errors, key=lambda t: t[1])
    x0 = ct_fbp(setup, fit, c["fbp_filter"]).clamp_min(0.0).float()
    x, _, _ = solve(fit, best_lam, int(c["tv_iters"]), x0)
    edge = best_lam in (errors[0][0], errors[-1][0])
    info = {
        "lambda": best_lam,
        "lambda_scale": scale,
        "cv_validation_views": val,
        "cv_path": [{"lambda": lam, "val_mse": err} for lam, err in errors],
        "cv_best_val_mse": best_err,
        "lambda_at_grid_edge": bool(edge),
        "iterations": int(c["tv_iters"]),
        "cv_iterations": int(c["tv_cv_iters"]),
    }
    return x, info


def _run_ct(name: str, task: Task, device: Any) -> tuple[np.ndarray, np.ndarray, dict, float]:
    setup = ct_setup(task, device)
    c = HUMAN_CT
    t0 = time.perf_counter()
    values: dict[str, Any] = {
        "data": "readings, m = log(I0 / reading)" if setup.i0 is not None else "projections",
        "I0": "per projection, mean of 4 bins at each end of the row"
        if torch.is_tensor(setup.i0)
        else setup.i0,
        "fitted_views": len(setup.fit_views),
        "geometry": "nominal (no detector shift, tilt or angle offset)",
    }
    if name == "fbp":
        mu = ct_fbp(setup, setup.fit_views, c["fbp_filter"])
        values.update(filter=c["fbp_filter"], angular_weights="trapezoidal")
    elif name == "tikhonov":
        op = setup.operator(setup.fit_views)
        mu, its, rel = cg_tikhonov(
            op,
            setup.data(setup.fit_views),
            c["tikhonov_alpha"],
            c["tikhonov_maxit"],
            c["tikhonov_tol"],
        )
        values.update(
            alpha=c["tikhonov_alpha"], cg_iterations=its, relative_residual=rel, x0="zeros"
        )
    elif name == "tv_nominal":
        mu, info = ct_tv(setup)
        values.update(info)
    else:  # pragma: no cover - guarded by run_human_baseline
        raise ConfigError(f"{name!r} is not a CT baseline")
    if setup.device.type == "cuda":
        torch.cuda.synchronize(setup.device)
    seconds = time.perf_counter() - t0
    mu = mu.detach().double().cpu()
    return mu.numpy(), setup.predict(mu), values, seconds


# =============================================================================================
# thermography: PPT and TSR
# =============================================================================================
@dataclass
class ThermoSetup:
    """A real thermography task as the classical methods see it."""

    frames: np.ndarray  # (fitted frames, n, n) raw counts
    times_s: np.ndarray  # frame times after the first post-flash frame
    frame_rate_hz: float
    alpha_m2_s: float
    alpha_unitless: float
    thickness_m: float
    nz: int


def thermo_setup(task: Task) -> ThermoSetup:
    """The fitted frames and the constants of the brief (``task.data.known``)."""
    k = task.data.known
    unitless = dict(k.get("unitless") or {})
    need = ("frame_times_s", "frame_rate_hz", "alpha_pvc_m2_s")
    missing = [key for key in need if key not in k] + [
        key for key in ("alpha_pvc", "L0_m") if key not in unitless
    ]
    if missing:
        raise ConfigError(f"task {task.name!r} lacks the thermography constants {missing}")
    fit = task.fit_mask()
    frames = _whole_slices(fit)
    if len(frames) < 3:
        raise ConfigError("the thermography methods need at least three fully fitted frames")
    times = np.asarray(k["frame_times_s"], dtype=np.float64)
    return ThermoSetup(
        frames=task.data.y.double().numpy()[frames],
        times_s=times[frames],
        frame_rate_hz=float(k["frame_rate_hz"]),
        alpha_m2_s=float(k["alpha_pvc_m2_s"]),
        alpha_unitless=float(unitless["alpha_pvc"]),
        thickness_m=float(unitless["L0_m"]),
        nz=int(task.shape[-1]),
    )


def resample_frames(
    frames: np.ndarray, times: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of ``frames`` (times along axis 0) onto an even grid of step ``dt``
    from the first to the last time."""
    t = np.asarray(times, dtype=np.float64)
    tu = np.arange(t[0], t[-1] + 0.5 * dt, dt)
    idx = np.clip(np.searchsorted(t, tu, side="right") - 1, 0, len(t) - 2)
    w = ((tu - t[idx]) / (t[idx + 1] - t[idx]))[:, None, None]
    return frames[idx] * (1.0 - w) + frames[idx + 1] * w, tu


def semi_infinite_ambient(frames: np.ndarray, t_flash: np.ndarray, t_max: float) -> float:
    """The ambient level under the semi-infinite cooling law ``y = c + A t^-1/2``: least squares
    per pixel over the frames with ``t ≤ t_max`` (at least three), the median of ``c`` over the
    pixels (robust to the defect pixels, whose cooling departs from the law)."""
    use = np.flatnonzero(t_flash <= t_max)
    if use.size < 3:
        use = np.arange(min(3, len(t_flash)))
    design = np.stack([np.ones(use.size), t_flash[use] ** -0.5], axis=1)
    coef = np.linalg.lstsq(design, frames[use].reshape(use.size, -1), rcond=None)[0]
    return float(np.median(coef[0]))


def _lift(setup: ThermoSetup, depth_m: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
    """A defect mask with depths as a diffusivity volume on the task grid (the bulk unitless
    diffusivity, the defect ``alpha_contrast`` times lower over ``defect_thickness``)."""
    from ...baselines.thermography import depth_to_alpha_volume

    c = HUMAN_THERMO
    vol = depth_to_alpha_volume(
        torch.as_tensor(depth_m).double() / setup.thickness_m,
        torch.as_tensor(mask).bool(),
        setup.nz,
        1.0,
        setup.alpha_unitless,
        setup.alpha_unitless / float(c["alpha_contrast"]),
        defect_thickness=float(c["defect_thickness"]),
    )
    return vol.numpy()


def _run_thermo(name: str, task: Task) -> tuple[np.ndarray, dict, dict[str, np.ndarray], float]:
    from ...baselines.thermography import ppt, tsr

    setup = thermo_setup(task)
    c = HUMAN_THERMO
    t0 = time.perf_counter()
    values: dict[str, Any] = {
        "fitted_frames": len(setup.times_s),
        "frame_times_s": setup.times_s.tolist(),
        "alpha_m2_s": setup.alpha_m2_s,
        "mask_k": c["mask_k"],
    }
    if name == "ppt":
        dt = float(c["ppt_dt_s"])
        even, tu = resample_frames(setup.frames, setup.times_s, dt)
        res = ppt(
            torch.as_tensor(even),
            dt,
            setup.alpha_m2_s,
            freq_range=tuple(c["ppt_freq_range_hz"]),
            mask_k=float(c["mask_k"]),
        )
        values.update(
            dt_s=dt,
            samples=int(tu.size),
            freq_range_hz=list(c["ppt_freq_range_hz"]),
            frequencies_hz=[float(f) for f in res["freqs"]],
        )
    elif name == "tsr":
        use = setup.times_s >= float(c["tsr_skip_s"])  # the flash frame is left out
        if int(use.sum()) < 3:
            use = np.ones_like(use)
        frames = setup.frames[use]
        t_flash = setup.times_s[use] + 1.0 / setup.frame_rate_hz  # first frame one period after
        ambient = semi_infinite_ambient(frames, t_flash, float(c["tsr_semi_infinite_s"]))
        rise = np.maximum(frames - ambient, 1.0)
        order = int(max(2, min(int(c["tsr_order"]), len(t_flash) - 3)))
        res = tsr(
            torch.as_tensor(rise),
            1.0,
            setup.alpha_m2_s,
            order=order,
            mask_k=float(c["mask_k"]),
            times=t_flash,
        )
        values.update(
            ambient_counts=ambient,
            order=order,
            times_after_flash_s=t_flash.tolist(),
            frames_used=int(use.sum()),
            semi_infinite_up_to_s=float(c["tsr_semi_infinite_s"]),
        )
    else:  # pragma: no cover - guarded by run_human_baseline
        raise ConfigError(f"{name!r} is not a thermography baseline")
    depth = res["depth"].double()
    mask = res["mask"].bool()
    volume = _lift(setup, depth, mask)
    seconds = time.perf_counter() - t0
    values.update(
        mask_fraction=float(mask.double().mean()),
        depth_median_mm=float(depth[mask].median() * 1e3) if bool(mask.any()) else None,
    )
    arrays = {
        "mask_2d": mask.numpy(),
        "depth_mm": (depth * 1e3).numpy(),
        "contrast": res["contrast"].double().numpy(),
    }
    return volume, values, arrays, seconds


# =============================================================================================
# entry point
# =============================================================================================
def run_human_baseline(
    name: str,
    task: Any,
    out_dir: str | Path,
    seed: int = 0,
    *,
    budget: str | int | None = None,
    device: str = "auto",
    reuse: bool = True,
    timeout: float | None = None,
) -> EvidencePacket:
    """Run the human baseline ``name`` on a real task and write its experiment directory.

    Args:
        name: a condition of :data:`HUMAN_BASELINES`.
        task: the task with its hidden part (:class:`~nefi.scientist.task.Task`, a
            :class:`~nefi.scientist.bench.tasks.TaskBundle` or a task directory); the methods
            read only the public data and constants, plus how the task stores its CT data and
            its App. H model file.
        out_dir: output directory (``out_dir/task``, ``out_dir/experiment``).
        seed: seed of a model-file baseline's inversion (the classical methods are
            deterministic).
        budget: replaces the task's nefi budget (model-file baselines only).
        device: device of the inversion or the CT iterations.
        reuse: return the stored result of an identical earlier run.
        timeout: wall-clock limit of a model-file baseline (default: ``FIXED_TIMEOUT``).

    Returns:
        The :class:`~nefi.scientist.evidence.EvidencePacket` (``recon`` absolute).
    """
    from .baselines import FIXED_TIMEOUT, _task, run_fixed_model

    if name not in HUMAN_BASELINES:
        raise ConfigError(f"unknown human baseline {name!r}; known: {tuple(HUMAN_BASELINES)}")
    b = HUMAN_BASELINES[name]
    t = _task(task)
    out = Path(out_dir)
    if b.kind == "model":
        return run_fixed_model(
            t,
            human_source(name, t),
            out,
            budget=budget,
            seed=seed,
            model_id=name,
            device=device,
            timeout=FIXED_TIMEOUT if timeout is None else float(timeout),
            reuse=reuse,
        )
    exp = out / "experiment"
    if reuse:
        stored = _stored(exp, name)
        if stored is not None:
            return stored
    public = t.public()
    public.save(out / "task", include_hidden=False)
    ev = _evidence_args(t)
    if b.family == "ct":
        field, pred, values, seconds = _run_ct(name, t, device)
        dev = str(_device(device))
        arrays: dict[str, np.ndarray] = {}
        packet = compute_evidence(
            model_id=name,
            y=t.data.y.double(),
            pred=pred,
            noise_model="gaussian",
            field=field_stats(field),
            run=RunStats(seconds=seconds, device=dev, stop=["completed"]),
            n_params=0,
            **ev,
        )
    else:
        field, values, arrays, seconds = _run_thermo(name, t)
        pred = None
        obs, hold = ev["observed"], ev["holdout"]
        packet = EvidencePacket(
            model_id=name,
            ok=True,
            sigma=ev["sigma"],
            sigma_source=ev["sigma_source"],
            sigma_data=ev["sigma_data"],
            noise_model="none",
            field=field_stats(field),
            run=RunStats(seconds=seconds, device="cpu", stop=["completed"]),
            n_fit=int((obs & ~hold).sum()),
            n_holdout=int(hold.sum()),
            holdout_kind=ev["holdout_kind"],
            slice_axis=ev["slice_axis"],
            verdict=(
                f"{name}: a classical thermography method; a defect mask and depths, no "
                "prediction of the frames (no χ)"
            ),
        )
    record = _method_record(name, t, values)
    record["seconds"] = seconds
    record["device"] = packet.run.device if packet.run else None
    _write(exp, packet, t, field, pred, record, **arrays)
    packet.recon = str((exp / RECON_FILE).resolve())
    return packet


def definitions_table() -> list[dict[str, str]]:
    """Rows ``{"condition", "family", "kind", "definition", "citation"}`` of every human
    baseline (for reports)."""
    return [asdict(b) | {"condition": b.name} for b in HUMAN_BASELINES.values()]


__all__ = [
    "HUMAN_BASELINES",
    "HUMAN_CT",
    "HUMAN_THERMO",
    "METHOD_FILE",
    "TASK_FAMILIES",
    "CTSetup",
    "HumanBaseline",
    "ThermoSetup",
    "angular_weights",
    "cg_tikhonov",
    "ct_fbp",
    "ct_predict_at",
    "ct_setup",
    "ct_tv",
    "definitions_table",
    "human_baselines_for",
    "human_source",
    "operator_norm2",
    "resample_frames",
    "run_human_baseline",
    "semi_infinite_ambient",
    "thermo_setup",
    "tv_pdhg",
]
