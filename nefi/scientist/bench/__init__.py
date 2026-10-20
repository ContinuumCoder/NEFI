"""The hidden-physics benchmark of :mod:`nefi.scientist` (design §9).

* :mod:`.tasks` — eight task generators whose briefs omit one mechanism of the data generator
  (:func:`make_task`, :data:`TASK_NAMES`);
* :mod:`.baselines` — the literal (brief-only) and oracle (true physics) model files and
  :func:`run_fixed_model`, an experiment without a language model; real-instrument tasks run
  their hand-built reference model in the oracle slot (:func:`reference_source`);
* :mod:`.human` — the published methods practitioners use on the real-instrument data (FBP,
  Tikhonov and TV for CT; NeFTY App. H, PPT and TSR for thermography) as fixed conditions
  (:func:`run_human_baseline`);
* :mod:`.evaluate` — PSNR / SSIM against the hidden truth, ``fit_ok``, the mechanism rubric,
  the predictive χ of the held-out entries and costs (:func:`evaluate`);
* :mod:`.campaign` — tasks × conditions × models × seeds, sharded and resumable, for API and
  external agents (:func:`run_campaign`, :func:`prepare`, :func:`collect`, :func:`report`);
* :mod:`.transfer` — the transfer test: a run's accepted model on a second recording of the
  same instrument, its instrument parameters frozen (``collect(out, transfer=True)``);
* :mod:`.facts` — candidate instrument facts of the real tasks, checked on the recordings;
* :mod:`.commands` — the command-line entry points.

Example::

    from nefi.scientist.bench import make_task, oracle_source, run_fixed_model, evaluate
    task = make_task("camera_blur", seed=0, size="tiny")
    packet = run_fixed_model(task, oracle_source(task), "runs/tiny-oracle", budget=200)
    evaluate(task, "runs/tiny-oracle")["mechanism"]
"""

from __future__ import annotations

from .baselines import (
    expert_source,
    literal_source,
    oracle_source,
    reference_source,
    run_fixed_model,
)
from .campaign import CONDITIONS, collect, prepare, report, run_campaign
from .evaluate import check_rubric, evaluate
from .human import HUMAN_BASELINES, run_human_baseline
from .tasks import PUBLIC_NAMES, TASK_NAMES, TaskBundle, generate, make_task, register_task

__all__ = [
    "CONDITIONS",
    "HUMAN_BASELINES",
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
    "reference_source",
    "register_task",
    "report",
    "run_campaign",
    "run_fixed_model",
    "run_human_baseline",
]
