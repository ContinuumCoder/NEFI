"""Reference forward models of the benchmark and fixed-model runs without a language model.

Every benchmark task ships two complete model files in its hidden part:

* the **literal** model (:func:`literal_source`) implements only what the brief says: the
  ``literal`` condition, the lower reference of every task;
* the **oracle** model (:func:`oracle_source`) implements the true physics with the hidden
  parameters as bounded ``PARAMS``, as a perfect agent would write it: the ``oracle`` condition,
  the upper reference. A real-instrument task has no planted physics; its oracle slot holds the
  hand-built **reference** model (:func:`reference_source`; reports call the condition
  ``reference``), and the published methods practitioners use on such data are further fixed
  conditions (:mod:`.human`).

:func:`run_fixed_model` runs any model file on a task through the sandboxed runner, exactly as
an agent's experiment runs, and returns its :class:`~nefi.scientist.evidence.EvidencePacket`::

    from nefi.scientist.bench import make_task
    from nefi.scientist.bench.baselines import oracle_source, run_fixed_model
    task = make_task("camera_blur", seed=0)
    packet = run_fixed_model(task, oracle_source(task), "runs/bench/oracle/camera_blur-0")
    packet.chi_holdout, packet.params
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..evidence import EvidencePacket
from ..sandbox import EVIDENCE_FILE, JOB_FILE, MODEL_FILE
from ..task import Task

#: wall-clock limit of one fixed-model experiment (s)
FIXED_TIMEOUT = 1800.0


def _task(task: Any, *, hidden: bool = True) -> Task:
    if isinstance(task, Task):
        return task
    if hasattr(task, "to_task") and callable(task.to_task):
        return task.to_task()
    return Task.load(Path(task), hidden=hidden)


def literal_source(task: Any) -> str:
    """The literal model file of a benchmark task (only what the brief says).

    Args:
        task: a task with its hidden truth (:class:`~nefi.scientist.task.Task`, a
            :class:`~nefi.scientist.bench.tasks.TaskBundle` or a task directory).
    """
    if hasattr(task, "literal_source") and isinstance(task.literal_source, str):
        return task.literal_source
    t = _task(task)
    src = None if t.hidden is None else t.hidden.extra.get("literal_source")
    if not src:
        raise ValueError(f"task {t.name!r} has no literal model (not a benchmark task?)")
    return str(src)


def oracle_source(task: Any) -> str:
    """The oracle model file of a benchmark task (the true physics, hidden values as PARAMS).

    For a real-instrument task, whose physics nobody planted, this is its hand-built reference
    model (:func:`reference_source`), which the ``oracle`` condition runs.
    """
    if hasattr(task, "oracle_source") and isinstance(task.oracle_source, str):
        return task.oracle_source
    t = _task(task)
    src = None if t.hidden is None else t.hidden.oracle_source
    if not src:
        raise ValueError(f"task {t.name!r} has no oracle model (not a benchmark task?)")
    return str(src)


def reference_source(task: Any) -> str:
    """The reference model file of a real-instrument task: the hand-built model of the
    instrument, tuned over many variants (``hidden.extra["reference_source"]``, formerly
    ``"expert_source"``; the same text is its ``oracle_source``, which the ``oracle`` condition
    runs and the reports label ``reference``). For a simulated task it is the oracle model."""
    if hasattr(task, "hidden_extra") and isinstance(task.hidden_extra, dict):
        extra = task.hidden_extra
    else:
        t = _task(task)
        extra = {} if t.hidden is None else dict(t.hidden.extra)
    for key in ("reference_source", "expert_source"):
        src = extra.get(key)
        if isinstance(src, str) and src:
            return src
    return oracle_source(task)


#: the former name of :func:`reference_source`
expert_source = reference_source


def _stored(workdir: Path, source: str, seed: int, budget: Any) -> EvidencePacket | None:
    """The stored packet of an identical earlier run of ``workdir`` (or ``None``)."""
    try:
        if (workdir / MODEL_FILE).read_text() != source:
            return None
        job = json.loads((workdir / JOB_FILE).read_text())
        if int(job.get("seed", -1)) != int(seed) or job.get("budget") != budget:
            return None
        packet = EvidencePacket.load(workdir / EVIDENCE_FILE)
    except (OSError, ValueError, KeyError):
        return None
    packet.figures = {k: str((workdir / v).resolve()) for k, v in packet.figures.items()}
    if packet.recon:
        packet.recon = str((workdir / packet.recon).resolve())
    return packet


def run_fixed_model(
    task: Any,
    source: str,
    out_dir: str | Path,
    budget: str | int | None = None,
    seed: int = 0,
    *,
    model_id: str = "fixed",
    device: str = "auto",
    timeout: float = FIXED_TIMEOUT,
    figures: bool = True,
    reuse: bool = True,
) -> EvidencePacket:
    """Run one model file on a task through the sandboxed runner, without any language model.

    Writes ``out_dir/task/`` (the public task files; hidden files are never copied) and the
    experiment directory ``out_dir/experiment/`` (``model.py``, ``job.json``,
    ``evidence.json``, ``recon.npz``, figures, logs).

    Args:
        task: a :class:`~nefi.scientist.task.Task` (its public part is used), a
            :class:`~nefi.scientist.bench.tasks.TaskBundle` or a task directory.
        source: the model file.
        out_dir: output directory of this run.
        budget: replaces the task's nefi budget (``None`` keeps it; the model's ``BUDGET`` can
            still lower it).
        seed: seed of the inversion.
        model_id: id written into the evidence (e.g. ``"literal"`` / ``"oracle"``).
        device: ``"auto"`` or a device.
        timeout: wall-clock limit (s).
        figures: draw the evidence figures.
        reuse: return the stored packet when the same source, seed and budget already ran in
            ``out_dir`` (resumable campaigns).

    Returns:
        The :class:`~nefi.scientist.evidence.EvidencePacket` (figure and ``recon`` paths
        absolute); a failure packet when the model could not be run.
    """
    from ..sandbox import run as sandbox_run

    out = Path(out_dir)
    workdir = out / "experiment"
    if reuse:
        stored = _stored(workdir, source, seed, budget)
        if stored is not None:
            return stored
    if isinstance(task, str | Path) and (Path(task) / "task.yaml").is_file():
        task_dir = Path(task)
    else:
        task_dir = _task(task, hidden=False).public().save(out / "task", include_hidden=False)
    res = sandbox_run(
        source,
        task_dir,
        workdir,
        timeout=float(timeout),
        model_id=model_id,
        seed=int(seed),
        device=device,
        budget=budget,
        figures=figures,
    )
    return res.packet


__all__ = [
    "FIXED_TIMEOUT",
    "expert_source",
    "literal_source",
    "oracle_source",
    "reference_source",
    "run_fixed_model",
]
