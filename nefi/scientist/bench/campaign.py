"""Benchmark campaigns: tasks × conditions × models × seeds, sharded, resumable, reported.

Conditions (``nefi.scientist`` design §9):

==================  ======================================================================
``literal``         the brief-only model file, no agent (:func:`~.baselines.literal_source`)
``oracle``          the true physics, no agent (:func:`~.baselines.oracle_source`); for a
                    real-instrument task its hand-built reference model, labelled
                    ``reference`` in the reports
``fbp``,            real CT tasks: published methods with the nominal geometry
``tikhonov``,       (:mod:`.human`)
``tv_nominal``
``nefty_app_h``,    real thermography: the NeFTY App. H model as published and the classical
``ppt``, ``tsr``    thermography methods (:mod:`.human`)
``scientist``       the agent with ``max_rounds`` experiments (default 6; 12 on real tasks)
``real_scientist``  the agent with 12 experiments
``one_shot``        the agent with one experiment
``no_images``       as ``scientist``, figures are not shown to the agent
``misfit_only``     as ``scientist``, evidence without hold-out, residual structure or score
==================  ======================================================================

Two ways to drive the agent conditions:

* **API** — :func:`run_campaign` runs :class:`~nefi.scientist.loop.Scientist` with a language
  model per entry of ``models`` (or :class:`~nefi.scientist.llm.MockBackend` with ``mock``);
* **external** — :func:`prepare` writes one session directory per run for a coding agent that
  drives the ``nefi scientist-session-*`` commands, and :func:`collect` evaluates the finished
  ones (``outcome.json``) afterwards.

The fixed conditions never need an agent: :func:`run_campaign` and :func:`collect` run them
(:func:`~.baselines.run_fixed_model`, :func:`~.human.run_human_baseline`) whenever their result
is missing; a human baseline runs only on the tasks it applies to
(:func:`~.human.human_baselines_for`).

Directory layout (agent-facing directories use the task's neutral public name, so neither a
path nor ``PROTOCOL.md`` reveals the hidden mechanism)::

    OUT/
      _hidden/<task>/seed<k>/                     task.yaml, data.npz, hidden.yaml, hidden.npz
      _hidden/<task>/transfer_seed<k>/            the second recording of a real task
      <public>/literal/seed<k>/                   task/, experiment/, result.json
      <public>/oracle/seed<k>/
      <public>/<condition>/<model>/seed<k>/       API session run directory + result.json
      <public>/<condition>/seed<k>/               external session run directory + result.json
      <run>/transfer/                             transfer.json and the transfer experiment
      MANIFEST.json                               runs prepared for external agents
      campaign.json                               campaign settings (size, budget, ...)
      results.csv  report.md  figures/

Every number in the report maps to a ``result.json`` (or a ``transfer.json``) and a run
directory. Runs whose ``result.json`` exists are skipped, so a campaign can be resumed or split
into shards (``shard="i/n"`` takes every n-th run starting at index i) that share ``OUT``.
``collect(out, transfer=True)`` adds the transfer test (:mod:`.transfer`): every finished run
of a real task applied to a second recording of the instrument.

Example::

    from nefi.scientist.bench.campaign import report, run_campaign
    out = run_campaign(["camera_blur"], ["literal", "oracle", "scientist"],
                       ["claude-opus-5-5"], seeds=3, out="runs/bench", shard="0/2")
    print(report(out))
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
import shutil
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...bench.report import format_mean_ci, markdown_table, mean_ci
from ...errors import ConfigError
from .evaluate import evaluate, write_result
from .human import HUMAN_BASELINES, human_baselines_for
from .tasks import PUBLIC_NAMES, REAL_TASK_NAMES, TASK_NAMES, make_task
from .transfer import SECOND_RECORDINGS, TRANSFER_COLUMNS, TRANSFER_DIR, merge_transfer

log = logging.getLogger("nefi.scientist.bench")

#: the published methods of the real-instrument tasks (:mod:`.human`), fixed conditions
HUMAN_CONDITIONS: tuple[str, ...] = tuple(HUMAN_BASELINES)
#: every condition, in report order
CONDITIONS: tuple[str, ...] = (
    "literal",
    *HUMAN_CONDITIONS,
    "oracle",
    "scientist",
    "real_scientist",
    "one_shot",
    "no_images",
    "misfit_only",
)
#: the literal and oracle model files (the references of ``psnr_gain`` / ``oracle_gap``)
REFERENCE_CONDITIONS: tuple[str, ...] = ("literal", "oracle")
#: conditions without an agent
FIXED_CONDITIONS: tuple[str, ...] = ("literal", *HUMAN_CONDITIONS, "oracle")
AGENT_CONDITIONS: tuple[str, ...] = (
    "scientist",
    "real_scientist",
    "one_shot",
    "no_images",
    "misfit_only",
)
#: conditions of a grid when none are given (human baselines only where they apply)
DEFAULT_CONDITIONS: tuple[str, ...] = (
    "literal",
    *HUMAN_CONDITIONS,
    "oracle",
    "scientist",
    "one_shot",
    "no_images",
    "misfit_only",
)
DEFAULT_MODELS: tuple[str, ...] = ("claude-opus-5-5", "claude-sonnet-5-5")
DEFAULT_SEEDS = 3
DEFAULT_MAX_ROUNDS = 6
#: experiments of the multi-round agent conditions on a real-instrument task (and of
#: ``real_scientist`` everywhere)
REAL_MAX_ROUNDS = 12
#: how the reports name a condition of a real-instrument task
REAL_LABELS: dict[str, str] = {"oracle": "reference"}
RESULT_FILE = "result.json"
ERROR_FILE = "error.json"
RESULTS_CSV = "results.csv"
REPORT_FILE = "report.md"
MANIFEST_FILE = "MANIFEST.json"
CAMPAIGN_FILE = "campaign.json"
HIDDEN_DIR = "_hidden"
FIGURES_DIR = "figures"
OUTCOME_FILE = "outcome.json"
#: columns of ``results.csv`` (in order; further keys of ``result.json`` are not exported)
COLUMNS: tuple[str, ...] = (
    "task",
    "public_task",
    "condition",
    "model",
    "agent_model",
    "driver",
    "seed",
    "size",
    "ok",
    "psnr",
    "ssim",
    "psnr_gain",
    "oracle_gap",
    "psnr_literal",
    "psnr_oracle",
    "chi_holdout",
    "predictive_chi",
    "predictive_rmse",
    "holdout_kind",
    "chi_fit",
    "structure",
    "score",
    "accepted",
    "fit_ok",
    "mechanism",
    "mechanism_checks",
    "params",
    "rounds",
    "max_rounds",
    "experiments",
    "models_proposed",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "total_tokens",
    "requests",
    "cost_usd",
    "agent_seconds",
    "active_seconds",
    "compute_seconds",
    "seconds",
    "stop_reason",
    "chosen_model_id",
    "best_model_id",
    "backend",
    "run_dir",
    "error",
    # real-instrument tasks (no pixel truth): the mechanisms a model contains and the
    # dataset-label metrics (``evaluate.register_real_metric``)
    "mechanisms_present",
    "iou_2d",
    "dice_2d",
    "precision_2d",
    "recall_2d",
    "defects_detected",
    "defects_total",
    # the transfer test (``collect --transfer``): the model on a second recording
    *TRANSFER_COLUMNS,
)
_INT_COLS = {
    "seed",
    "rounds",
    "max_rounds",
    "experiments",
    "models_proposed",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "total_tokens",
    "requests",
    "defects_detected",
    "defects_total",
    "transfer_defects_detected",
    "transfer_defects_total",
}
_BOOL_COLS = {"ok", "accepted", "fit_ok"}
_TEXT_COLS = {
    "task",
    "public_task",
    "condition",
    "model",
    "agent_model",
    "driver",
    "size",
    "mechanism",
    "mechanism_checks",
    "params",
    "stop_reason",
    "chosen_model_id",
    "best_model_id",
    "backend",
    "run_dir",
    "error",
    "mechanisms_present",
    "holdout_kind",
    "transfer_mode",
    "transfer_per_scan",
    "transfer_error",
}


# =============================================================================================
# conditions and runs
# =============================================================================================
def is_real(task: str) -> bool:
    """True for the name of a real-instrument task (:data:`~.tasks.REAL_TASK_NAMES`)."""
    return str(task) in REAL_TASK_NAMES


def condition_settings(
    condition: str,
    max_rounds: int | None = None,
    *,
    real: bool = False,
    real_max_rounds: int | None = None,
) -> dict[str, Any]:
    """Session settings of an agent condition: rounds, evidence mode, images and flags.

    Rounds: ``one_shot`` 1, ``real_scientist`` :data:`REAL_MAX_ROUNDS` (12); the other
    conditions ``max_rounds`` (default :data:`DEFAULT_MAX_ROUNDS`, 6) on a simulated task and
    ``real_max_rounds`` (default 12) on a real-instrument task (``real=True``).

    Example::

        condition_settings("misfit_only")   # {'max_rounds': 6, 'evidence': 'misfit_only', ...}
        condition_settings("scientist", real=True)["max_rounds"]     # 12
    """
    if condition not in AGENT_CONDITIONS:
        raise ConfigError(
            f"{condition!r} is not an agent condition; agent conditions: {AGENT_CONDITIONS}"
        )
    if condition == "one_shot":
        rounds = 1
    elif condition == "real_scientist":
        rounds = REAL_MAX_ROUNDS
    elif real:
        rounds = int(REAL_MAX_ROUNDS if real_max_rounds is None else real_max_rounds)
    else:
        rounds = int(DEFAULT_MAX_ROUNDS if max_rounds is None else max_rounds)
    return {
        "max_rounds": rounds,
        "evidence": "misfit_only" if condition == "misfit_only" else "full",
        "images": condition != "no_images",
        "flags": [condition] if condition in ("no_images", "misfit_only") else [],
    }


def applies(condition: str, task: str) -> bool:
    """Whether ``condition`` runs on benchmark task ``task`` (a human baseline only on the tasks
    of its family; every other condition everywhere)."""
    if condition in HUMAN_CONDITIONS:
        return condition in human_baselines_for(task)
    return True


def fixed_conditions_for(task: str) -> tuple[str, ...]:
    """The conditions without an agent that :func:`collect` runs for ``task``: literal, the
    human baselines that apply, and the oracle (the reference model of a real task)."""
    return tuple(c for c in FIXED_CONDITIONS if applies(c, task))


def _slug(text: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(text)) or "model"


def public_name(task: str) -> str:
    """The agent-visible name of benchmark task ``task`` (used in run-directory paths)."""
    return PUBLIC_NAMES.get(task, task)


_BENCH_OF_PUBLIC = {v: k for k, v in PUBLIC_NAMES.items()}


@dataclass(frozen=True)
class RunSpec:
    """One run of the grid.

    Attributes:
        task: benchmark task name.
        condition: one of :data:`CONDITIONS`.
        seed: task / inversion seed.
        model: language model (API runs), ``None`` for fixed and external runs.
        driver: ``"fixed"`` (literal / oracle), ``"api"`` or ``"external"``.
    """

    task: str
    condition: str
    seed: int
    model: str | None = None
    driver: str = "api"

    def rel_dir(self) -> Path:
        """Run directory relative to the campaign directory."""
        base = Path(public_name(self.task)) / self.condition
        if self.driver == "api":
            base = base / _slug(self.model or "model")
        return base / f"seed{self.seed}"

    def label(self) -> str:
        m = f"/{self.model}" if self.model else ""
        return f"{self.task}/{self.condition}{m}/seed{self.seed}"


def _as_list(v: Any, default: Sequence[str]) -> list[str]:
    if v is None:
        return list(default)
    if isinstance(v, str):
        return [s.strip() for s in v.split(",") if s.strip()]
    return [str(s) for s in v]


def _seed_list(seeds: Any) -> list[int]:
    if seeds is None:
        return list(range(DEFAULT_SEEDS))
    if isinstance(seeds, int):
        return list(range(int(seeds)))
    if isinstance(seeds, str):
        return [int(s) for s in seeds.split(",") if s.strip()]
    return [int(s) for s in seeds]


def parse_shard(shard: str | Sequence[int] | None) -> tuple[int, int]:
    """``"i/n"`` → ``(i, n)`` with ``0 <= i < n`` (``None`` → ``(0, 1)``)."""
    if shard is None or shard == "":
        return 0, 1
    if isinstance(shard, str):
        try:
            i, n = (int(p) for p in shard.split("/"))
        except ValueError as e:
            raise ConfigError(f"shard must look like 'i/n' (e.g. '0/4'), got {shard!r}") from e
    else:
        i, n = (int(p) for p in shard)
    if n < 1 or not 0 <= i < n:
        raise ConfigError(f"shard {shard!r}: need 0 <= i < n")
    return i, n


def grid(
    tasks: Iterable[str] | None = None,
    conditions: Iterable[str] | None = None,
    models: Iterable[str] | None = None,
    seeds: Any = DEFAULT_SEEDS,
) -> list[RunSpec]:
    """All runs of a campaign in a fixed order (task, seed, condition, model).

    Fixed conditions run once per task and seed; agent conditions once per model. A human
    baseline is skipped on the tasks it does not apply to (:func:`applies`); without
    ``conditions`` the grid is :data:`DEFAULT_CONDITIONS`.
    """
    tasks_ = _as_list(tasks, TASK_NAMES)
    conds = _as_list(conditions, DEFAULT_CONDITIONS)
    unknown = [c for c in conds if c not in CONDITIONS]
    if unknown:
        raise ConfigError(f"unknown conditions {unknown}; conditions: {CONDITIONS}")
    bad = [t for t in tasks_ if t not in PUBLIC_NAMES and t not in TASK_NAMES]
    if bad:
        from .tasks import task_names

        if any(t not in task_names() for t in bad):
            raise ConfigError(f"unknown tasks {bad}; tasks: {', '.join(task_names())}")
    models_ = _as_list(models, DEFAULT_MODELS)
    runs: list[RunSpec] = []
    for task in tasks_:
        for seed in _seed_list(seeds):
            for cond in conds:
                if not applies(cond, task):
                    continue
                if cond in FIXED_CONDITIONS:
                    runs.append(RunSpec(task, cond, seed, None, "fixed"))
                else:
                    runs.extend(RunSpec(task, cond, seed, m, "api") for m in models_)
    return runs


# =============================================================================================
# task directories
# =============================================================================================
def hidden_dir(out: str | Path, task: str, seed: int) -> Path:
    """``OUT/_hidden/<task>/seed<k>``: the full task (public and hidden files)."""
    return Path(out) / HIDDEN_DIR / task / f"seed{int(seed)}"


def second_recording_dir(out: str | Path, task: str, seed: int) -> Path:
    """``OUT/_hidden/<task>/transfer_seed<k>``: the second recording of a real task (the
    transfer test; :func:`~.transfer.ensure_recording`), next to the task's hidden files."""
    return Path(out) / HIDDEN_DIR / task / f"transfer_seed{int(seed)}"


def ensure_task(out: str | Path, task: str, seed: int, size: str = "default") -> Path:
    """Generate (once) the task directory with its hidden truth under ``OUT/_hidden``.

    Concurrent shards may call this for the same task: the directory is written to a temporary
    name and renamed, and an existing complete directory is reused.
    """
    from ..task import Task

    d = hidden_dir(out, task, seed)
    if (d / "task.yaml").is_file() and Task.has_hidden(d):
        return d
    d.parent.mkdir(parents=True, exist_ok=True)
    tmp = d.with_name(f"{d.name}.tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    make_task(task, seed=seed, size=size).save(tmp)
    try:
        os.replace(tmp, d)
    except OSError:  # another process won the race
        shutil.rmtree(tmp, ignore_errors=True)
    return d


def _settings(out: Path) -> dict[str, Any]:
    p = out / CAMPAIGN_FILE
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            return {}
    return {}


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def _record_settings(out: Path, **kw: Any) -> None:
    s = _settings(out)
    s.update({k: v for k, v in kw.items() if v is not None})
    s.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
    s["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    _write_json(out / CAMPAIGN_FILE, s)


# =============================================================================================
# running
# =============================================================================================
def _identity(spec: RunSpec, size: str, **extra: Any) -> dict[str, Any]:
    return {
        "task": spec.task,
        "public_task": public_name(spec.task),
        "condition": spec.condition,
        "model": spec.model or "",
        "driver": spec.driver,
        "seed": spec.seed,
        "size": size,
        "run_dir": str(spec.rel_dir()),
        **extra,
    }


def _load_hidden(out: Path, task: str, seed: int, size: str):
    from ..task import Task

    return Task.load(ensure_task(out, task, seed, size), hidden=True)


def _run_fixed(
    spec: RunSpec, out: Path, size: str, budget: Any, device: str, timeout: float | None = None
) -> dict[str, Any]:
    from .baselines import FIXED_TIMEOUT, literal_source, oracle_source, run_fixed_model
    from .human import human_source, run_human_baseline

    task = _load_hidden(out, spec.task, spec.seed, size)
    run_dir = out / spec.rel_dir()
    source: str | None
    if spec.condition in HUMAN_CONDITIONS:
        if not applies(spec.condition, spec.task):
            raise ConfigError(f"{spec.condition!r} does not apply to task {spec.task!r}")
        kind = HUMAN_BASELINES[spec.condition].kind
        source = human_source(spec.condition, task) if kind == "model" else None
        run_human_baseline(
            spec.condition, task, run_dir, spec.seed, budget=budget, device=device, timeout=timeout
        )
    else:
        source = literal_source(task) if spec.condition == "literal" else oracle_source(task)
        run_fixed_model(
            hidden_dir(out, spec.task, spec.seed),
            source,
            run_dir,
            budget=budget,
            seed=spec.seed,
            model_id=spec.condition,
            device=device,
            timeout=FIXED_TIMEOUT if timeout is None else float(timeout),
        )
    res = evaluate(task, run_dir / "experiment", source=source)
    res.update(_identity(spec, size, agent_model="", backend=None))
    res["driver"] = "fixed"
    return res


def _backend(model: str, mock: Any, effort: str | None):
    from ..llm import MockBackend, make_backend

    if mock:
        return MockBackend(None if mock is True else mock)
    return make_backend(model, effort=effort or "high")


def _run_api(
    spec: RunSpec,
    out: Path,
    size: str,
    max_rounds: int | None,
    mock: Any,
    budget: Any,
    device: str,
    effort: str | None,
    real_max_rounds: int | None = None,
) -> dict[str, Any]:
    from ..loop import Scientist, ScientistConfig

    task = _load_hidden(out, spec.task, spec.seed, size)
    run_dir = out / spec.rel_dir()
    if (run_dir / "session.json").is_file() and not (run_dir / OUTCOME_FILE).is_file():
        k = 1
        while run_dir.with_name(f"{run_dir.name}.incomplete{k}").exists():
            k += 1
        run_dir.rename(run_dir.with_name(f"{run_dir.name}.incomplete{k}"))
    if not (run_dir / OUTCOME_FILE).is_file():
        cond = condition_settings(
            spec.condition,
            max_rounds,
            real=is_real(spec.task),
            real_max_rounds=real_max_rounds,
        )
        cfg = ScientistConfig(
            model=spec.model or "",
            max_rounds=cond["max_rounds"],
            images=cond["images"],
            evidence=cond["evidence"],
            seed=spec.seed,
            device=device,
            budget=budget,
            effort=effort or "high",
            run_dir=str(run_dir),
        )
        Scientist(task.public(), _backend(spec.model or "", mock, effort), cfg).run()
    res = evaluate(task, run_dir)
    ident = {"driver": "api", "model": spec.model or ""}
    res.update(
        _identity(
            spec, size, agent_model=_agent_model(run_dir, ident, res), backend=res.get("backend")
        )
    )
    return res


def run_campaign(
    tasks: Iterable[str] | None = None,
    conditions: Iterable[str] | None = None,
    models: Iterable[str] | None = None,
    seeds: Any = DEFAULT_SEEDS,
    out: str | Path = "runs/scientist_bench",
    shard: str | None = None,
    max_rounds: int | None = DEFAULT_MAX_ROUNDS,
    mock: Any = None,
    size: str = "default",
    *,
    budget: str | int | None = None,
    device: str = "auto",
    effort: str | None = None,
    write_report: bool = True,
    real_max_rounds: int | None = REAL_MAX_ROUNDS,
    fixed_timeout: float | None = None,
) -> Path:
    """Run (this shard of) the benchmark grid and rebuild ``results.csv`` / ``report.md``.

    Args:
        tasks: benchmark tasks (default: all eight, :data:`~.tasks.TASK_NAMES`).
        conditions: conditions (default :data:`DEFAULT_CONDITIONS`).
        models: language models of the agent conditions (default :data:`DEFAULT_MODELS`).
        seeds: number of seeds (``3`` → 0, 1, 2) or explicit seeds.
        out: campaign directory (shared by all shards).
        shard: ``"i/n"``: run every n-th run of the grid starting at index i.
        max_rounds: experiments of the ``scientist``, ``no_images`` and ``misfit_only`` runs on
            a simulated task (``one_shot`` always has one, ``real_scientist`` 12).
        mock: ``True`` (default mock script) or a mock-script path: replace every language model
            with :class:`~nefi.scientist.llm.MockBackend` (tests, CI; no network).
        size: task size (``"default"`` or ``"tiny"``).
        budget: replaces each task's nefi budget per experiment (smoke tests).
        device: device of the inversions.
        effort: effort level of the language models.
        write_report: rebuild ``results.csv``, ``report.md`` and the figures at the end.
        real_max_rounds: experiments of those runs on a real-instrument task (default 12).
        fixed_timeout: wall-clock limit of each fixed model-file run (default
            :data:`~.baselines.FIXED_TIMEOUT`, 30 min; raise it on a fully loaded GPU).

    Returns:
        The campaign directory.

    Runs whose ``result.json`` exists are skipped. A run that fails for an infrastructure
    reason (no API key, network) writes ``error.json`` instead and is retried next time.
    """
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    runs = grid(tasks, conditions, models, seeds)
    i, n = parse_shard(shard)
    mine = runs[i::n]
    _record_settings(
        out_p,
        size=size,
        budget=budget,
        max_rounds=None if max_rounds is None else int(max_rounds),
        real_max_rounds=None if real_max_rounds is None else int(real_max_rounds),
    )
    for spec in mine:
        run_dir = out_p / spec.rel_dir()
        if (run_dir / RESULT_FILE).is_file():
            continue
        t0 = time.time()
        try:
            if spec.driver == "fixed":
                res = _run_fixed(spec, out_p, size, budget, device, fixed_timeout)
            else:
                res = _run_api(
                    spec,
                    out_p,
                    size,
                    max_rounds,
                    mock,
                    budget,
                    device,
                    effort,
                    real_max_rounds=real_max_rounds,
                )
        except Exception as e:  # noqa: BLE001 - one failed run must not end the campaign
            log.error("run %s failed: %s", spec.label(), e)
            _write_json(
                run_dir / ERROR_FILE,
                {"run": spec.label(), "error": f"{type(e).__name__}: {e}", "time": time.time()},
            )
            continue
        res["wall_seconds"] = time.time() - t0
        write_result(run_dir / RESULT_FILE, res)
        (run_dir / ERROR_FILE).unlink(missing_ok=True)
        log.info("run %s: psnr %s, mechanism %s", spec.label(), res.get("psnr"), res["mechanism"])
    if write_report:
        report(out_p)
    return out_p


# =============================================================================================
# external agents: prepare and collect
# =============================================================================================
def _manifest(out: Path) -> dict[str, Any]:
    p = out / MANIFEST_FILE
    if p.is_file():
        try:
            return json.loads(p.read_text())
        except (OSError, ValueError):
            pass
    return {"format": 1, "runs": [], "fixed": [], "conditions": {}}


def prepare(
    tasks: Iterable[str] | None = None,
    seeds: Any = DEFAULT_SEEDS,
    out: str | Path = "runs/scientist_bench",
    size: str = "default",
    conditions: Iterable[str] | None = ("scientist",),
    *,
    max_rounds: int | None = DEFAULT_MAX_ROUNDS,
    budget: str | int | None = None,
    agent_model: str | None = None,
    experiment_timeout: float = 900.0,
    real_max_rounds: int | None = REAL_MAX_ROUNDS,
) -> list[str]:
    """Prepare session directories for an external coding agent.

    For every task × seed the full task is written once to ``OUT/_hidden/<task>/seed<k>/`` and,
    for every agent condition, a session is initialized in ``OUT/<public>/<condition>/seed<k>/``
    with ``nefi scientist-session-init`` semantics: public task files only, the condition's
    experiment budget (``one_shot`` = 1, ``real_scientist`` 12, otherwise ``max_rounds`` on a
    simulated task and ``real_max_rounds`` on a real-instrument task) and evidence mode
    (``misfit_only`` sets the session's evidence mode; ``no_images`` is a flag the driver must
    honour: do not look at the figures). ``MANIFEST.json`` lists the pending runs, the settings
    of every condition and the fixed runs (literal, the human baselines that apply, oracle /
    reference) that :func:`collect` executes.

    Args:
        tasks: benchmark tasks (default: all eight).
        seeds: number of seeds or explicit seeds.
        out: campaign directory.
        size: task size.
        conditions: conditions to prepare; fixed conditions are only recorded (they need no
            agent), unknown ones raise.
        max_rounds: experiments of the multi-round conditions on a simulated task (default 6).
        budget: replaces each task's nefi budget per experiment.
        agent_model: free-text name of the external agent's model, recorded in the manifest
            (``collect`` uses it when ``outcome.json`` names none).
        experiment_timeout: wall-clock limit of one experiment (s).
        real_max_rounds: the same on a real-instrument task (default 12).

    Returns:
        The run directories created or found (absolute paths), in grid order.
    """
    from ..session import Session, SessionConfig

    out_p = Path(out).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    conds = _as_list(conditions, ("scientist",))
    unknown = [c for c in conds if c not in CONDITIONS]
    if unknown:
        raise ConfigError(f"unknown conditions {unknown}; conditions: {CONDITIONS}")
    man = _manifest(out_p)
    known = {r["run_dir"]: r for r in man.get("runs", [])}
    fixed = {(f["task"], int(f["seed"])) for f in man.get("fixed", [])}
    created: list[str] = []
    for task in _as_list(tasks, TASK_NAMES):
        for seed in _seed_list(seeds):
            hdir = ensure_task(out_p, task, seed, size)
            fixed.add((task, int(seed)))
            for cond in conds:
                if cond in FIXED_CONDITIONS:
                    continue
                real = is_real(task)
                st = condition_settings(
                    cond, max_rounds, real=real, real_max_rounds=real_max_rounds
                )
                man["conditions"][f"{cond}:real" if real else cond] = st
                spec = RunSpec(task, cond, seed, None, "external")
                run_dir = out_p / spec.rel_dir()
                cfg = SessionConfig(
                    max_rounds=st["max_rounds"],
                    evidence=st["evidence"],
                    images=st["images"],
                    seed=int(seed),
                    budget=budget,
                    experiment_timeout=float(experiment_timeout),
                )
                Session.create(hdir, run_dir, cfg, driver="external")
                rel = str(spec.rel_dir())
                entry = known.get(rel) or {}
                entry.update(
                    task=task,
                    public_task=public_name(task),
                    condition=cond,
                    seed=int(seed),
                    run_dir=rel,
                    hidden_dir=str(hdir.relative_to(out_p)),
                    max_rounds=st["max_rounds"],
                    evidence=st["evidence"],
                    images=st["images"],
                    flags=st["flags"],
                    driver="external",
                    status="done" if (run_dir / OUTCOME_FILE).is_file() else "pending",
                )
                if agent_model is not None or "agent_model" not in entry:
                    entry["agent_model"] = agent_model or ""
                known[rel] = entry
                created.append(str(run_dir))
    man.update(
        format=1,
        size=size,
        budget=budget,
        updated=time.strftime("%Y-%m-%dT%H:%M:%S"),
        runs=sorted(known.values(), key=lambda r: r["run_dir"]),
        fixed=[
            {"task": t, "seed": s, "conditions": list(fixed_conditions_for(t))}
            for t, s in sorted(fixed)
        ],
        instructions=(
            "Drive every pending run with the nefi scientist-session-* commands from inside its "
            "run directory (start with PROTOCOL.md there) and honour its flags: no_images = do "
            "not look at any figure; misfit_only = the session prints only the fit on the fitted "
            "entries, and the agent must not read evidence/, experiments/ or outcome.json of the "
            "run. Never read _hidden/ or other runs. Finish each run with "
            "scientist-session-finish; then run the collect step of the benchmark."
        ),
    )
    man.setdefault("created", man["updated"])
    _write_json(out_p / MANIFEST_FILE, man)
    _record_settings(
        out_p,
        size=size,
        budget=budget,
        max_rounds=None if max_rounds is None else int(max_rounds),
        real_max_rounds=None if real_max_rounds is None else int(real_max_rounds),
    )
    return created


def _identify(out: Path, run_dir: Path, man: Mapping[str, Any]) -> dict[str, Any] | None:
    """Benchmark identity of a run directory (manifest entry, else parsed from the path)."""
    rel = str(run_dir.relative_to(out))
    for r in man.get("runs", []):
        if r.get("run_dir") == rel:
            return dict(r)
    parts = Path(rel).parts
    if len(parts) not in (3, 4) or not parts[-1].startswith("seed"):
        return None
    pub, cond = parts[0], parts[1]
    if cond not in CONDITIONS:
        return None
    try:
        seed = int(parts[-1][4:])
    except ValueError:
        return None
    task = _BENCH_OF_PUBLIC.get(pub, pub)
    driver = "fixed" if cond in FIXED_CONDITIONS else ("api" if len(parts) == 4 else "external")
    model = parts[2] if len(parts) == 4 else ""
    return {"task": task, "condition": cond, "seed": seed, "model": model, "driver": driver}


def _agent_model(run_dir: Path, ident: Mapping[str, Any], res: Mapping[str, Any]) -> str:
    try:
        raw = json.loads((run_dir / OUTCOME_FILE).read_text())
    except (OSError, ValueError):
        raw = {}
    for key in ("agent_model", "model_name"):
        if raw.get(key):
            return str(raw[key])
    meta = (raw.get("config") or {}).get("agent_model")
    if meta:
        return str(meta)
    if ident.get("driver") == "api":
        return str(ident.get("model") or raw.get("backend") or "")
    if ident.get("agent_model"):
        return str(ident["agent_model"])
    backend = res.get("backend") or raw.get("backend")
    return str(backend or "")


def _has_timing(result_path: Path) -> bool:
    """False for a ``result.json`` written before ``agent_seconds`` or ``predictive_chi``
    existed (re-evaluated)."""
    try:
        res = json.loads(result_path.read_text())
    except (OSError, ValueError):
        return False
    return "agent_seconds" in res and "predictive_chi" in res


def _session_dirs(out: Path) -> list[Path]:
    found = []
    for p in sorted(out.rglob(OUTCOME_FILE)):
        rel = p.relative_to(out)
        if rel.parts and rel.parts[0] in (HIDDEN_DIR, FIGURES_DIR):
            continue
        if any(".incomplete" in part or ".tmp" in part for part in rel.parts):
            continue
        found.append(p.parent)
    return found


def collect(
    out: str | Path,
    *,
    run_fixed: bool = True,
    device: str = "auto",
    force: bool = False,
    transfer: bool = False,
    transfer_tasks: Iterable[str] | None = None,
) -> str:
    """Evaluate every finished run in ``out`` and rebuild ``results.csv`` / ``report.md``.

    Every run directory with an ``outcome.json`` (external or API sessions) is evaluated against
    the hidden truth in ``OUT/_hidden`` and gets a ``result.json`` next to it (re-evaluated when
    ``outcome.json`` is newer, when the result predates the timing columns ``agent_seconds`` /
    ``active_seconds`` or the ``predictive_chi`` column, or with ``force``). With ``run_fixed``
    the fixed runs of every task × seed seen (:func:`fixed_conditions_for`: literal, the human
    baselines that apply, oracle / reference) are executed when their result is missing. With
    ``transfer`` every evaluated run of a real task with a second recording then gets its
    transfer test (:func:`run_transfers`; ``transfer_tasks`` restricts it to some tasks).

    Returns:
        The markdown report.
    """
    out_p = Path(out).resolve()
    man = _manifest(out_p)
    st = _settings(out_p)
    size = str(man.get("size") or st.get("size") or "default")
    budget = man.get("budget", st.get("budget"))
    pairs: set[tuple[str, int]] = {(f["task"], int(f["seed"])) for f in man.get("fixed", [])}
    changed = False
    for run_dir in _session_dirs(out_p):
        ident = _identify(out_p, run_dir, man)
        if ident is None:
            log.warning("collect: cannot identify the run in %s; skipped", run_dir)
            continue
        pairs.add((ident["task"], int(ident["seed"])))
        res_p = run_dir / RESULT_FILE
        if (
            res_p.is_file()
            and not force
            and res_p.stat().st_mtime >= (run_dir / OUTCOME_FILE).stat().st_mtime
            and _has_timing(res_p)
        ):
            continue
        task = _load_hidden(out_p, ident["task"], int(ident["seed"]), size)
        res = evaluate(task, run_dir)
        spec = RunSpec(
            ident["task"],
            ident["condition"],
            int(ident["seed"]),
            ident.get("model") or None,
            ident.get("driver", "external"),
        )
        res.update(_identity(spec, size, agent_model=_agent_model(run_dir, ident, res)))
        res["run_dir"] = str(run_dir.relative_to(out_p))
        res["driver"] = res.get("driver") or ident.get("driver", "external")
        write_result(res_p, res)
        changed = True
    for r in man.get("runs", []):
        r["status"] = "done" if (out_p / r["run_dir"] / OUTCOME_FILE).is_file() else "pending"
    if man.get("runs"):
        _write_json(out_p / MANIFEST_FILE, man)
    if run_fixed:
        hid = out_p / HIDDEN_DIR
        if hid.is_dir():
            for tdir in hid.iterdir():
                for sdir in tdir.glob("seed*"):
                    if sdir.name[4:].isdigit():
                        pairs.add((tdir.name, int(sdir.name[4:])))
        for task, seed in sorted(pairs):
            for cond in fixed_conditions_for(task):
                spec = RunSpec(task, cond, seed, None, "fixed")
                res_p = out_p / spec.rel_dir() / RESULT_FILE
                if res_p.is_file() and not force:
                    continue
                try:
                    res = _run_fixed(spec, out_p, size, budget, device)
                except Exception as e:  # noqa: BLE001
                    log.error("fixed run %s failed: %s", spec.label(), e)
                    continue
                write_result(res_p, res)
                changed = True
    if transfer:
        n = run_transfers(
            out_p, tasks=transfer_tasks, size=size, budget=budget, device=device, force=force
        )
        changed = changed or n > 0
    if changed:
        log.info("collect: results updated in %s", out_p)
    return report(out_p)


def run_transfers(
    out: str | Path,
    *,
    tasks: Iterable[str] | None = None,
    conditions: Iterable[str] | None = None,
    seeds: Any = None,
    size: str | None = None,
    budget: str | int | None = None,
    device: str = "auto",
    force: bool = False,
    timeout: float | None = None,
) -> int:
    """The transfer test (:mod:`.transfer`) of every evaluated run of a real task that has a
    second recording: agent runs and the fixed conditions (literal, the reference, the human
    baselines). Each gets ``<run>/transfer/transfer.json`` (redone when its ``result.json`` is
    newer, with another transfer version, or with ``force``); the second recordings are built
    once per task and seed under ``OUT/_hidden/<task>/transfer_seed<k>``. ``tasks``,
    ``conditions`` and ``seeds`` restrict the runs (parallel processes can split a campaign by
    task). Returns the number of transfer tests run."""
    from .transfer import ensure_recording, transfer_fresh, transfer_run

    out_p = Path(out).resolve()
    man = _manifest(out_p)
    st = _settings(out_p)
    size = str(size or man.get("size") or st.get("size") or "default")
    if budget is None:
        budget = man.get("budget", st.get("budget"))
    want = set(_as_list(tasks, ())) if tasks is not None else None
    conds = set(_as_list(conditions, ())) if conditions is not None else None
    seed_set = set(_seed_list(seeds)) if seeds is not None else None
    recordings: dict[tuple[str, int], Any] = {}
    done = 0
    for p in sorted(out_p.rglob(RESULT_FILE)):
        rel = p.relative_to(out_p)
        if rel.parts and rel.parts[0] in (HIDDEN_DIR, FIGURES_DIR):
            continue
        if any(".incomplete" in part or ".tmp" in part for part in rel.parts):
            continue
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        task, cond = str(r.get("task")), str(r.get("condition"))
        seed = int(r.get("seed") or 0)
        if task not in SECOND_RECORDINGS or (want is not None and task not in want):
            continue
        if (conds is not None and cond not in conds) or (seed_set and seed not in seed_set):
            continue
        run_dir = p.parent
        if not force and transfer_fresh(run_dir, RESULT_FILE):
            continue
        try:
            key = (task, seed)
            if key not in recordings:
                d = second_recording_dir(out_p, task, seed)
                recordings[key] = ensure_recording(d, task, seed, size)
            res = transfer_run(
                _load_hidden(out_p, task, seed, size),
                run_dir,
                run_dir / TRANSFER_DIR,
                condition=None if cond in AGENT_CONDITIONS else cond,
                recording=recordings[key],
                seed=seed,
                size=size,
                device=device,
                budget=budget,
                timeout=timeout,
            )
        except Exception as e:  # noqa: BLE001 - one failed transfer must not end the others
            log.error("transfer of %s failed: %s", rel.parent, e)
            continue
        done += 1
        log.info(
            "transfer %s: χ %s%s",
            rel.parent,
            res.get("transfer_chi"),
            f" ({res['error']})" if res.get("error") else "",
        )
    return done


# =============================================================================================
# results table
# =============================================================================================
def _cell(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, float):
        return "" if not math.isfinite(v) else repr(round(v, 6))
    if isinstance(v, dict | list):
        return json.dumps(v, separators=(",", ":"), default=str)
    return v


def _parse(col: str, v: str) -> Any:
    if v is None or v == "":
        return None
    if col in _BOOL_COLS:
        return v.strip().lower() in ("true", "1", "yes")
    if col in _TEXT_COLS:
        return v
    try:
        return int(v) if col in _INT_COLS else float(v)
    except ValueError:
        return v


def load_results(out: str | Path) -> list[dict[str, Any]]:
    """All ``result.json`` files of a campaign as rows (``psnr_gain`` / ``oracle_gap`` filled
    from the literal and oracle rows of the same task and seed; the transfer columns from
    ``<run>/transfer/transfer.json`` when the run has one)."""
    out_p = Path(out)
    rows: list[dict[str, Any]] = []
    for p in sorted(out_p.rglob(RESULT_FILE)):
        rel = p.relative_to(out_p)
        if rel.parts and rel.parts[0] in (HIDDEN_DIR, FIGURES_DIR):
            continue
        if any(".incomplete" in part for part in rel.parts):
            continue
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        r.setdefault("run_dir", str(rel.parent))
        rows.append(merge_transfer(r, p.parent))
    return fill_gains(rows)


def fill_gains(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Set ``psnr_literal`` / ``psnr_oracle`` / ``psnr_gain`` / ``oracle_gap`` of every row from
    the literal and oracle rows of its task and seed (in place; returns ``rows``)."""
    ref: dict[tuple[str, int, str], float] = {}
    for r in rows:
        if r.get("condition") in REFERENCE_CONDITIONS and _finite(r.get("psnr")):
            ref[(str(r["task"]), int(r["seed"]), str(r["condition"]))] = float(r["psnr"])
    for r in rows:
        key = (str(r.get("task")), int(r.get("seed") or 0))
        lit, orc = ref.get((*key, "literal")), ref.get((*key, "oracle"))
        r["psnr_literal"], r["psnr_oracle"] = lit, orc
        ok = _finite(r.get("psnr"))
        r["psnr_gain"] = float(r["psnr"]) - lit if (ok and lit is not None) else None
        r["oracle_gap"] = orc - float(r["psnr"]) if (ok and orc is not None) else None
    return rows


def rows_to_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    """``results.csv`` text (:data:`COLUMNS`; ``mechanisms_present`` joined with ``;``)."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(COLUMNS), extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        row = {c: _cell(r.get(c)) for c in COLUMNS}
        present = r.get("mechanisms_present")
        if isinstance(present, list | tuple):
            row["mechanisms_present"] = ";".join(str(m) for m in present)
        w.writerow(row)
    return buf.getvalue()


def read_results_csv(path: str | Path) -> list[dict[str, Any]]:
    """Rows of a ``results.csv`` with typed values."""
    with open(path, newline="") as f:
        return [{k: _parse(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def write_results_csv(out: str | Path, rows: Sequence[Mapping[str, Any]] | None = None) -> Path:
    """Write ``OUT/results.csv`` from ``rows`` (default: every ``result.json`` of ``out``)."""
    out_p = Path(out)
    rows = load_results(out_p) if rows is None else rows
    p = out_p / RESULTS_CSV
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(rows_to_csv(rows))
    os.replace(tmp, p)
    return p


# =============================================================================================
# report
# =============================================================================================
def _finite(v: Any) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _ci(values: Iterable[Any], precision: int = 3) -> str:
    vals = [float(v) for v in values if _finite(v)]
    if not vals:
        return "—"
    m, hw, _ = mean_ci(vals)
    return format_mean_ci(m, hw, precision)


def _rate(rows: Sequence[Mapping[str, Any]], pred) -> str:
    vals = [1.0 if pred(r) else 0.0 for r in rows]
    if not vals:
        return "—"
    m, hw, _ = mean_ci(vals)
    return format_mean_ci(m, hw, 2)


def _model_label(r: Mapping[str, Any]) -> str:
    if r.get("condition") in FIXED_CONDITIONS:
        return "—"
    if r.get("driver") == "external":
        return f"external: {r.get('agent_model') or 'unnamed'}"
    return str(r.get("model") or r.get("agent_model") or "—")


def _order(values: Iterable[str], preferred: Sequence[str]) -> list[str]:
    vals = list(dict.fromkeys(values))
    return [v for v in preferred if v in vals] + sorted(v for v in vals if v not in preferred)


def is_real_row(r: Mapping[str, Any]) -> bool:
    """True for a result of a real-instrument task (no planted mechanism, no pixel truth)."""
    return r.get("mechanism") == "real" or str(r.get("task")) in REAL_TASK_NAMES


def results_tables(rows: Sequence[Mapping[str, Any]]) -> str:
    """The markdown tables of a campaign (mean ± 95 % CI over seeds, Student t): the
    hidden-physics tables of the simulated tasks and, for real-instrument tasks, a separate
    table (:func:`real_tables`)."""
    rows = list(rows)
    if not rows:
        return "_no results yet_\n"
    real = [r for r in rows if is_real_row(r)]
    simulated = [r for r in rows if not is_real_row(r)]
    out = [_simulated_tables(simulated)] if simulated else []
    if real:
        out.append(real_tables(real))
    return "\n".join(out)


def _present_counts(g: Sequence[Mapping[str, Any]]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for r in g:
        v = r.get("mechanisms_present")
        if isinstance(v, str):
            v = [s for s in v.split(";") if s]
        for m in v or []:
            counts[str(m)] += 1
    if not counts:
        return "—"
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{k} {c}/{len(g)}" for k, c in items)


def real_label(condition: str) -> str:
    """The report name of a condition of a real-instrument task (``oracle`` → ``reference``)."""
    return REAL_LABELS.get(str(condition), str(condition))


def _found(g: Sequence[Mapping[str, Any]], prefix: str = "") -> str:
    det, tot = f"{prefix}defects_detected", f"{prefix}defects_total"
    totals = [float(r[tot]) for r in g if _finite(r.get(tot))]
    if not totals:
        return "—"
    return f"{_ci((r.get(det) for r in g), 2)} / {int(max(totals))}"


def _seconds(g: Sequence[Mapping[str, Any]]) -> str:
    return _ci((r.get("active_seconds", r.get("compute_seconds")) for r in g), 3)


def _real_groups(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[tuple[str, str, str], list[Mapping[str, Any]]]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(str(r["task"]), str(r["condition"]), _model_label(r))].append(r)

    def order(item: tuple[tuple[str, str, str], Any]) -> tuple:
        (task, cond, model), _ = item
        return (task, CONDITIONS.index(cond) if cond in CONDITIONS else 99, model)

    return sorted(groups.items(), key=order)


def real_tables(rows: Sequence[Mapping[str, Any]]) -> str:
    """The real-instrument tables: every condition with the task's dataset-label metrics (2-D
    defect IoU / Dice and defects found for thermography, PSNR / SSIM against the dataset's
    reference reconstruction for CT), the predictive χ of the held-out slices and the
    mechanisms each model contains (recorded, never pass / fail), then the human baselines
    (:func:`human_baselines_table`). The ``oracle`` condition of a real task runs its
    hand-built reference model and is labelled ``reference``."""
    headers = [
        "task",
        "condition",
        "model",
        "n",
        "IoU 2-D ↑",
        "Dice 2-D ↑",
        "defects found",
        "PSNR (dB) ↑",
        "SSIM ↑",
        "predictive χ ↓",
        "mechanisms present",
        "rounds",
        "agent time (s)",
        "experiment time (s)",
    ]
    body = []
    for (task, cond, model), g in _real_groups(rows):
        body.append(
            [
                task,
                real_label(cond),
                model,
                len(g),
                _ci(r.get("iou_2d") for r in g),
                _ci(r.get("dice_2d") for r in g),
                _found(g),
                _ci(r.get("psnr") for r in g),
                _ci(r.get("ssim") for r in g),
                _ci((r.get("predictive_chi") for r in g), 3),
                _present_counts(g),
                _ci((r.get("rounds") for r in g), 2),
                _ci((r.get("agent_seconds") for r in g), 3),
                _seconds(g),
            ]
        )
    out = [
        "### Real instrument data",
        "",
        "Recorded data, no planted mechanism and no pixel truth: each task is scored by the "
        "labels its dataset provides, and `mechanisms present` counts the runs whose model "
        "contains each mechanism (a record, not a verdict). `predictive χ` is the RMS of "
        "(data − prediction) / σ over the held-out slices (whole projections or frames), with "
        "the same data-derived σ for every model: how well a model predicts data it never saw "
        "(no χ for methods that do not predict the data). `reference` is the task's hand-built "
        "reference model. Seeds change the initialization only (the hold-out is fixed slices).",
        "",
        markdown_table(headers, body),
        "",
    ]
    human = human_baselines_table(rows)
    if human:
        out.append(human)
    transfer = transfer_table(rows)
    if transfer:
        out.append(transfer)
    return "\n".join(out)


def transfer_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """The "Transfer to a second recording" section: every run with a transfer test
    (:mod:`.transfer`), its predictive χ on the task next to the predictive χ on the second
    recording, the second recording's labels and the parameters refitted there. Empty when no
    run has one."""
    t_rows = [r for r in rows if is_real_row(r) and r.get("transfer_mode")]
    if not t_rows:
        return ""
    headers = [
        "task",
        "condition",
        "model",
        "n",
        "mode",
        "predictive χ (task) ↓",
        "transfer χ ↓",
        "transfer PSNR (dB) ↑",
        "transfer SSIM ↑",
        "transfer IoU 2-D ↑",
        "transfer Dice 2-D ↑",
        "defects found",
        "per-scan parameters",
        "failed",
    ]
    body = []
    for (task, cond, model), g in _real_groups(t_rows):
        per = sorted({s for r in g for s in str(r.get("transfer_per_scan") or "").split(";") if s})
        failed = sum(1 for r in g if r.get("transfer_error"))
        body.append(
            [
                task,
                real_label(cond),
                model,
                len(g),
                str(g[0].get("transfer_mode")),
                _ci((r.get("predictive_chi") for r in g), 3),
                _ci((r.get("transfer_chi") for r in g), 3),
                _ci(r.get("transfer_psnr") for r in g),
                _ci(r.get("transfer_ssim") for r in g),
                _ci(r.get("transfer_iou") for r in g),
                _ci(r.get("transfer_dice") for r in g),
                _found(g, "transfer_"),
                ", ".join(per) or "—",
                f"{failed} / {len(g)}" if failed else "—",
            ]
        )
    recordings = []
    for task in sorted({str(r["task"]) for r in t_rows}):
        text = next((r.get("transfer_recording") for r in t_rows if r["task"] == task), None)
        spec = SECOND_RECORDINGS.get(task)
        text = text or (spec.description if spec is not None else "")
        recordings.append(f"- `{task}` ({_transfer_mode(t_rows, task)}): {text}.")
    return "\n".join(
        [
            "### Transfer to a second recording",
            "",
            "Each model is applied to a second recording of the same instrument with its "
            "instrument parameters frozen at the values fitted on the task; only the parameters "
            "its file marks `per_scan` (open-beam level, drift, ambient offset, flash amplitude "
            "and timing) are fitted again. `reinvert`: the field is inverted again on the second "
            "recording and `transfer χ` is the predictive χ of its held-out slices (with its own "
            "data-derived σ), next to its dataset labels. `predict`: no new fit; the field "
            "fitted on the task predicts views of the same scan that the task never used "
            "(σ of the task). A model of the instrument transfers; a model of one recording's "
            "data does not. The fixed conditions are re-applied by their own rules (model files "
            "written for the second recording, the published methods run again).",
            "",
            markdown_table(headers, body),
            "",
            *recordings,
            "",
        ]
    )


def _transfer_mode(rows: Sequence[Mapping[str, Any]], task: str) -> str:
    """The transfer mode of ``task`` in ``rows`` (``reinvert`` / ``predict``)."""
    return str(next((r.get("transfer_mode") for r in rows if r.get("task") == task), "—"))


def human_baselines_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """The ``human_baselines`` section of a report: the fixed conditions of every real task
    (literal, the published methods practitioners use on such data, and the hand-built
    reference) with their scores, then the definition and citation of each published method.
    Empty without real-task rows."""
    fixed = [r for r in rows if is_real_row(r) and r.get("condition") in FIXED_CONDITIONS]
    if not fixed:
        return ""
    headers = [
        "task",
        "baseline",
        "n",
        "PSNR (dB) ↑",
        "SSIM ↑",
        "IoU 2-D ↑",
        "Dice 2-D ↑",
        "defects found",
        "predictive χ ↓",
        "time (s)",
    ]
    body = []
    for (task, cond, _), g in _real_groups(fixed):
        body.append(
            [
                task,
                real_label(cond),
                len(g),
                _ci(r.get("psnr") for r in g),
                _ci(r.get("ssim") for r in g),
                _ci(r.get("iou_2d") for r in g),
                _ci(r.get("dice_2d") for r in g),
                _found(g),
                _ci((r.get("predictive_chi") for r in g), 3),
                _seconds(g),
            ]
        )
    seen = {str(r.get("condition")) for r in fixed}
    defs = [
        f"- `{name}` — {b.definition}. {b.citation}."
        for name, b in HUMAN_BASELINES.items()
        if name in seen
    ]
    if "literal" in seen:
        defs.insert(0, "- `literal` — the brief taken literally (a model file inverted by nefi).")
    if "oracle" in seen:
        defs.append(
            "- `reference` — the hand-built reference model of the task (tuned over many "
            "variants against the recording; a model file inverted by nefi)."
        )
    return "\n".join(
        [
            "### Human baselines",
            "",
            "The fixed conditions of the real tasks: what practitioners publish for such data, "
            "run as published on the fitted entries only (the hold-out never enters) and scored "
            "like the agents' models. `time` is the wall-clock time of the method (the "
            "inversion for model files).",
            "",
            markdown_table(headers, body),
            "",
            *defs,
            "",
        ]
    )


def _simulated_tables(rows: Sequence[Mapping[str, Any]]) -> str:
    """The hidden-physics tables of the simulated tasks."""
    rows = list(rows)
    tasks = _order((str(r["task"]) for r in rows), TASK_NAMES)
    conds = _order((str(r["condition"]) for r in rows), CONDITIONS)
    out: list[str] = []
    headers = [
        "task",
        "condition",
        "n",
        "PSNR (dB) ↑",
        "PSNR gain ↑",
        "χ_holdout",
        "fit_ok ↑",
        "recovered ↑",
        "rounds",
        "tokens",
        "agent time (s)",
    ]
    body = []
    for t in tasks:
        for c in conds:
            g = [r for r in rows if r["task"] == t and r["condition"] == c]
            if not g:
                continue
            body.append(
                [
                    t,
                    c,
                    len(g),
                    _ci(r.get("psnr") for r in g),
                    "—" if c == "literal" else _ci(r.get("psnr_gain") for r in g),
                    _ci((r.get("chi_holdout") for r in g), 3),
                    _rate(g, lambda r: bool(r.get("fit_ok"))),
                    _rate(g, lambda r: r.get("mechanism") == "recovered"),
                    _ci((r.get("rounds") for r in g), 2),
                    _ci((r.get("total_tokens") for r in g), 3),
                    _ci((r.get("agent_seconds") for r in g), 3),
                ]
            )
    out += ["### By task and condition", "", markdown_table(headers, body), ""]

    agents = [r for r in rows if r["condition"] not in FIXED_CONDITIONS]
    fixed = [r for r in rows if r["condition"] in FIXED_CONDITIONS]
    headers = [
        "model",
        "condition",
        "n",
        "PSNR (dB) ↑",
        "PSNR gain ↑",
        "oracle gap ↓",
        "fit_ok ↑",
        "recovered ↑",
        "partial",
        "rounds",
        "tokens",
        "cost (USD)",
        "agent time (s)",
        "experiment time (s)",
    ]
    body = []
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in fixed + agents:
        groups[(_model_label(r), str(r["condition"]))].append(r)
    for (model, cond), g in sorted(
        groups.items(),
        key=lambda kv: (CONDITIONS.index(kv[0][1]) if kv[0][1] in CONDITIONS else 99, kv[0][0]),
    ):
        body.append(
            [
                model,
                cond,
                len(g),
                _ci(r.get("psnr") for r in g),
                "—" if cond == "literal" else _ci(r.get("psnr_gain") for r in g),
                "—" if cond == "oracle" else _ci(r.get("oracle_gap") for r in g),
                _rate(g, lambda r: bool(r.get("fit_ok"))),
                _rate(g, lambda r: r.get("mechanism") == "recovered"),
                _rate(g, lambda r: r.get("mechanism") == "partial"),
                _ci((r.get("rounds") for r in g), 2),
                _ci((r.get("total_tokens") for r in g), 3),
                _ci((r.get("cost_usd") for r in g), 3),
                _ci((r.get("agent_seconds") for r in g), 3),
                _ci((r.get("active_seconds", r.get("compute_seconds")) for r in g), 3),
            ]
        )
    out += ["### By model and condition (all tasks)", "", markdown_table(headers, body), ""]

    headers = ["task", *conds]
    body = []
    for t in tasks:
        line = [t]
        for c in conds:
            g = [r for r in rows if r["task"] == t and r["condition"] == c]
            if not g:
                line.append("—")
                continue
            counts = {
                k: sum(1 for r in g if r.get("mechanism") == k)
                for k in ("recovered", "partial", "missing")
            }
            line.append(f"{counts['recovered']}/{counts['partial']}/{counts['missing']}")
        body.append(line)
    out += [
        "### Mechanism (recovered / partial / missing runs)",
        "",
        markdown_table(headers, body, ["l"] + ["c"] * len(conds)),
        "",
    ]
    return "\n".join(out)


def _rounds_curves(out: Path) -> dict[str, dict[int, dict[str, list[float]]]]:
    """Best-so-far score and PSNR per round of the ``scientist`` runs, by task."""
    curves: dict[str, dict[int, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: {"score": [], "psnr": []})
    )
    for p in sorted(out.rglob(RESULT_FILE)):
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if r.get("condition") != "scientist" or not r.get("rounds_detail"):
            continue
        best_score, best_psnr = math.inf, None
        for d in r["rounds_detail"]:
            if d.get("ok") and _finite(d.get("score")) and float(d["score"]) < best_score:
                best_score, best_psnr = float(d["score"]), d.get("psnr")
            if math.isfinite(best_score):
                c = curves[str(r["task"])][int(d["round"])]
                c["score"].append(best_score)
                if _finite(best_psnr):
                    c["psnr"].append(float(best_psnr))
    return curves


def make_figures(out: str | Path, rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """``figures/psnr_by_task.png`` and ``figures/scientist_rounds.png`` (matplotlib, Agg)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib is optional
        return {}
    out_p = Path(out)
    fig_dir = out_p / FIGURES_DIR
    made: dict[str, str] = {}
    rows = [r for r in rows if not is_real_row(r)]  # real tasks have no PSNR against a truth
    curves = _rounds_curves(out_p)
    if rows or curves:
        fig_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        tasks = _order((str(r["task"]) for r in rows), TASK_NAMES)
        conds = _order((str(r["condition"]) for r in rows), CONDITIONS)
        width = 0.8 / max(1, len(conds))
        fig, ax = plt.subplots(figsize=(max(6.0, 1.3 * len(tasks) + 2), 3.6), dpi=120)
        for j, c in enumerate(conds):
            means, errs = [], []
            for t in tasks:
                vals = [
                    float(r["psnr"])
                    for r in rows
                    if r["task"] == t and r["condition"] == c and _finite(r.get("psnr"))
                ]
                m, hw, _ = mean_ci(vals) if vals else (math.nan, math.nan, 0)
                means.append(m)
                errs.append(0.0 if not math.isfinite(hw) else hw)
            xs = [k + (j - (len(conds) - 1) / 2) * width for k in range(len(tasks))]
            ax.bar(xs, means, width, yerr=errs, capsize=2, label=c)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks, rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("PSNR (dB)")
        ax.set_title("PSNR by task and condition (mean ± 95 % CI over seeds)", fontsize=9)
        ax.legend(fontsize=7, ncol=min(3, len(conds)))
        fig.tight_layout()
        path = fig_dir / "psnr_by_task.png"
        fig.savefig(path)
        plt.close(fig)
        made["psnr_by_task"] = str(path.relative_to(out_p))
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), dpi=120)
        for task in _order(curves, TASK_NAMES):
            rs = sorted(curves[task])
            for ax, key in zip(axes, ("score", "psnr")):
                ys = [
                    sum(curves[task][k][key]) / len(curves[task][k][key])
                    if curves[task][k][key]
                    else math.nan
                    for k in rs
                ]
                ax.plot(rs, ys, marker="o", ms=3, label=task)
        axes[0].set_ylabel("best score so far ↓")
        axes[1].set_ylabel("PSNR of the best model so far (dB)")
        for ax in axes:
            ax.set_xlabel("round (experiment)")
        axes[1].legend(fontsize=7)
        fig.suptitle(
            "scientist condition: progress per round (mean over seeds and models)", fontsize=9
        )
        fig.tight_layout()
        path = fig_dir / "scientist_rounds.png"
        fig.savefig(path)
        plt.close(fig)
        made["scientist_rounds"] = str(path.relative_to(out_p))
    return made


def report(results_dir: str | Path) -> str:
    """Rebuild ``results.csv`` (from the ``result.json`` files, when there are any),
    ``report.md`` and ``figures/`` of a campaign directory; returns the markdown.

    With no ``result.json`` files the tables are built from an existing ``results.csv``.
    """
    out_p = Path(results_dir)
    if not out_p.is_dir():
        raise ConfigError(f"{out_p} is not a benchmark results directory")
    rows = load_results(out_p)
    if rows:
        write_results_csv(out_p, rows)
    elif (out_p / RESULTS_CSV).is_file():
        rows = fill_gains(read_results_csv(out_p / RESULTS_CSV))
    figs = make_figures(out_p, rows)
    st = _settings(out_p)
    drivers = sorted({str(r.get("driver")) for r in rows if r.get("driver")})
    lines = [
        "# nefi.scientist hidden-physics benchmark",
        "",
        f"{len(rows)} runs · tasks: {len({r['task'] for r in rows})} · drivers: "
        f"{', '.join(drivers) or '—'} · size: {st.get('size', '—')}",
        "",
        "Mean ± 95 % confidence interval over seeds (Student t; rates are means of 0/1 "
        "outcomes). PSNR compares the accepted model's reconstruction with the hidden truth "
        "after the task's alignment; `PSNR gain` is over the literal model of the same task and "
        "seed, `oracle gap` = PSNR(oracle) − PSNR(run); `fit_ok` means 0.8 ≤ χ_holdout ≤ 1.25; "
        "`recovered` means the hidden mechanism passed the task rubric. `agent time` runs from "
        "the agent's first command to the end of its session; `experiment time` is the "
        "wall-clock time of the experiments (sandbox start to evidence). Real-instrument "
        "tasks are reported in their own tables, with the published human baselines and, after "
        "`collect --transfer`, the transfer of every model to a second recording.",
        "",
        results_tables(rows),
    ]
    if figs:
        lines += ["### Figures", ""]
        lines += [f"![{k}]({v})" for k, v in figs.items()]
        lines.append("")
    text = "\n".join(lines)
    (out_p / REPORT_FILE).write_text(text)
    return text


__all__ = [
    "AGENT_CONDITIONS",
    "COLUMNS",
    "CONDITIONS",
    "DEFAULT_CONDITIONS",
    "DEFAULT_MODELS",
    "FIXED_CONDITIONS",
    "HUMAN_CONDITIONS",
    "REAL_MAX_ROUNDS",
    "REFERENCE_CONDITIONS",
    "RunSpec",
    "applies",
    "collect",
    "condition_settings",
    "ensure_task",
    "fill_gains",
    "fixed_conditions_for",
    "grid",
    "hidden_dir",
    "human_baselines_table",
    "is_real",
    "is_real_row",
    "load_results",
    "make_figures",
    "parse_shard",
    "prepare",
    "public_name",
    "read_results_csv",
    "real_label",
    "real_tables",
    "report",
    "results_tables",
    "rows_to_csv",
    "run_campaign",
    "run_transfers",
    "second_recording_dir",
    "transfer_table",
    "write_results_csv",
]
