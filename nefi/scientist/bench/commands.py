"""Command implementations of the benchmark (called by ``nefi scientist-make-task``,
``nefi scientist-bench`` and ``nefi scientist-report``).

::

    make_task(name, out, seed=0) -> str            # writes a task directory, returns its path
    bench(tasks, conditions, models, seeds, shard, out, max_rounds, mock) -> str
                                                   # runs the grid, returns the results directory
    report(results_dir) -> str                     # rebuilds the tables / figures, returns markdown
    prepare_cmd(...) -> str                        # session directories for an external agent
    collect_cmd(out) -> str                        # evaluates finished runs, returns markdown

``None`` arguments take the defaults of ``configs/scientist_bench.yaml`` when that file is
available (a source checkout), else :func:`builtin_defaults`.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import campaign
from .tasks import TASK_NAMES
from .tasks import make_task as _make_task

#: the default grid file of a source checkout
CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "scientist_bench.yaml"


def builtin_defaults() -> dict[str, Any]:
    """The benchmark grid of the design (used when no configuration file is found)."""
    return {
        "tasks": list(TASK_NAMES),
        "conditions": list(campaign.DEFAULT_CONDITIONS),
        "models": list(campaign.DEFAULT_MODELS),
        "seeds": campaign.DEFAULT_SEEDS,
        "max_rounds": campaign.DEFAULT_MAX_ROUNDS,
        "real_max_rounds": campaign.REAL_MAX_ROUNDS,
        "size": "default",
        "out": "runs/scientist_bench",
        "external_conditions": ["scientist"],
    }


def _rounds(max_rounds: int | None, d: dict[str, Any]) -> tuple[int, int]:
    """``(simulated, real)`` experiments of the multi-round conditions: a given ``max_rounds``
    applies to both, otherwise the configured defaults (6 and 12)."""
    if max_rounds is not None:
        return int(max_rounds), int(max_rounds)
    return int(d["max_rounds"]), int(d["real_max_rounds"])


def load_defaults(path: str | Path | None = None) -> dict[str, Any]:
    """Benchmark defaults: ``path`` (or ``configs/scientist_bench.yaml``) over the built-ins."""
    d = builtin_defaults()
    p = Path(path) if path is not None else CONFIG_PATH
    if p.is_file():
        import yaml

        loaded = yaml.safe_load(p.read_text()) or {}
        if isinstance(loaded, dict):
            d.update({k: v for k, v in loaded.items() if k in d and v is not None})
    return d


def _pick(value: Any, key: str, defaults: dict[str, Any]) -> Any:
    return defaults.get(key) if value is None else value


def task_size(size: Any, defaults: dict[str, Any] | None = None) -> str:
    """``"default"`` / ``"tiny"`` from a size option (an integer grid size ≤ 16 means tiny)."""
    if size is None:
        return str((defaults or {}).get("size") or "default")
    if isinstance(size, int) or (isinstance(size, str) and size.strip().isdigit()):
        return "tiny" if int(size) <= 16 else "default"
    return str(size)


def make_task(name: str, out: str, seed: int = 0) -> str:
    """Generate benchmark task ``name`` (default size) into the directory ``out``.

    The directory holds the public files (``task.yaml``, ``data.npz``) and the hidden truth
    (``hidden.yaml``, ``hidden.npz``); copy only the public files to an agent.

    Returns:
        The task directory.
    """
    task = _make_task(name, seed=int(seed), size="default")
    return str(task.save(out))


def bench(
    tasks: Sequence[str] | None = None,
    conditions: Sequence[str] | None = None,
    models: Sequence[str] | None = None,
    seeds: int | Sequence[int] | None = None,
    shard: str | None = None,
    out: str | None = None,
    max_rounds: int | None = None,
    mock: bool | str = False,
    *,
    size: str | int | None = None,
    budget: str | int | None = None,
    prepare: bool = False,
    collect: bool = False,
    agent_model: str | None = None,
    config: str | None = None,
) -> str:
    """Run the benchmark grid (or prepare / collect external-agent runs).

    Args:
        tasks, conditions, models: lists (``None``: the configured defaults).
        seeds: number of seeds or explicit seeds.
        shard: ``"i/n"``.
        out: campaign directory.
        max_rounds: experiments of the multi-round agent conditions (default: the configured
            ``max_rounds``, 6, on simulated tasks and ``real_max_rounds``, 12, on real ones; a
            given value applies to both).
        mock: ``True`` or a mock-script path: no language model is called.
        size: ``"default"`` or ``"tiny"`` (an integer grid size ≤ 16 means ``"tiny"``).
        budget: replaces each task's nefi budget per experiment.
        prepare: only write session directories for an external agent
            (:func:`~.campaign.prepare`) instead of running.
        collect: only evaluate finished runs and run the missing fixed conditions
            (:func:`~.campaign.collect`).
        agent_model: name of the external agent's model (``prepare``).
        config: a YAML file with defaults.

    Returns:
        The results (campaign) directory.
    """
    d = load_defaults(config)
    out_ = str(_pick(out, "out", d))
    if prepare:
        prepare_cmd(
            tasks,
            seeds,
            out_,
            size,
            conditions,
            max_rounds=max_rounds,
            agent_model=agent_model,
            budget=budget,
            config=config,
        )
        return out_
    if collect:
        collect_cmd(out_)
        return out_
    rounds, real_rounds = _rounds(max_rounds, d)
    path = campaign.run_campaign(
        _pick(tasks, "tasks", d),
        _pick(conditions, "conditions", d),
        _pick(models, "models", d),
        _pick(seeds, "seeds", d),
        out_,
        shard=shard,
        max_rounds=rounds,
        mock=mock or None,
        size=task_size(size, d),
        budget=budget,
        real_max_rounds=real_rounds,
    )
    return str(path)


def report(results_dir: str) -> str:
    """Rebuild ``results.csv``, ``report.md`` and ``figures/`` of ``results_dir``; returns the
    markdown report."""
    return campaign.report(results_dir)


def prepare_cmd(
    tasks: Sequence[str] | None = None,
    seeds: int | Sequence[int] | None = None,
    out: str | None = None,
    size: str | int | None = None,
    conditions: Sequence[str] | None = None,
    *,
    max_rounds: int | None = None,
    agent_model: str | None = None,
    budget: str | int | None = None,
    config: str | None = None,
) -> str:
    """Prepare external-agent session directories (``scientist-bench --prepare``).

    ``conditions=None`` prepares the configured ``external_conditions`` (default
    ``["scientist"]``).

    Returns:
        JSON text: the campaign directory, the manifest and the prepared run directories.
    """
    d = load_defaults(config)
    out_ = str(_pick(out, "out", d))
    rounds, real_rounds = _rounds(max_rounds, d)
    runs = campaign.prepare(
        _pick(tasks, "tasks", d),
        _pick(seeds, "seeds", d),
        out_,
        size=task_size(size, d),
        conditions=_pick(conditions, "external_conditions", d),
        max_rounds=rounds,
        budget=budget,
        agent_model=agent_model,
        real_max_rounds=real_rounds,
    )
    return json.dumps(
        {
            "out": str(Path(out_).resolve()),
            "manifest": str(Path(out_).resolve() / campaign.MANIFEST_FILE),
            "runs": runs,
            "next": "drive each run with nefi scientist-session-*, then collect",
        },
        indent=1,
    )


def collect_cmd(out: str) -> str:
    """Evaluate finished runs and run the missing fixed conditions (literal, oracle and the
    human baselines of the real tasks; ``scientist-bench --collect``); returns the markdown
    report."""
    return campaign.collect(out)


__all__ = [
    "CONFIG_PATH",
    "bench",
    "builtin_defaults",
    "collect_cmd",
    "load_defaults",
    "make_task",
    "prepare_cmd",
    "report",
    "task_size",
]
