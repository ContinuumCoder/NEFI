"""The hidden-physics benchmark of :mod:`nefi.scientist` (design §9).

* :mod:`.tasks` — eight task generators whose briefs omit one mechanism of the data generator
  (:func:`make_task`, :data:`TASK_NAMES`);
* :mod:`.baselines` — the literal (brief-only) and oracle (true physics) model files and
  :func:`run_fixed_model`, an experiment without a language model;
* :mod:`.evaluate` — PSNR / SSIM against the hidden truth, ``fit_ok``, the mechanism rubric and
  costs (:func:`evaluate`);
* :mod:`.campaign` — tasks × conditions × models × seeds, sharded and resumable, for API and
  external agents (:func:`run_campaign`, :func:`prepare`, :func:`collect`, :func:`report`);
* :mod:`.commands` — the command-line entry points.

Example::

    from nefi.scientist.bench import make_task, oracle_source, run_fixed_model, evaluate
    task = make_task("camera_blur", seed=0, size="tiny")
    packet = run_fixed_model(task, oracle_source(task), "runs/tiny-oracle", budget=200)
    evaluate(task, "runs/tiny-oracle")["mechanism"]
"""

from __future__ import annotations

from .baselines import expert_source, literal_source, oracle_source, run_fixed_model
from .campaign import CONDITIONS, collect, prepare, report, run_campaign
from .evaluate import check_rubric, evaluate
from .tasks import PUBLIC_NAMES, TASK_NAMES, TaskBundle, generate, make_task, register_task

__all__ = [
    "CONDITIONS",
    "PUBLIC_NAMES",
    "TASK_NAMES",
    "TaskBundle",
    "check_rubric",
    "collect",
    "evaluate",
    "expert_source",
    "generate",
    "literal_source",
    "make_task",
    "oracle_source",
    "prepare",
    "register_task",
    "report",
    "run_campaign",
    "run_fixed_model",
]
