"""Command-line steps of :mod:`nefi.scientist` (declared in :mod:`nefi.cli`).

::

    nefi scientist-run TASK_DIR [--model M] [--rounds N] [--out ROOT | --run-dir DIR]
                       [--mock | --script FILE | --replay TRANSCRIPT] [--no-images]
                       [--evidence full|misfit_only] [--budget B] [--seed S] [--device D]
    nefi scientist-make-task NAME --out DIR [--seed S]
    nefi scientist-bench [--tasks a,b] [--conditions …] [--models …] [--seeds 3]
                         [--shard i/n] [--max-rounds N] [--mock] [--size default|tiny] [--budget B]
                         [--prepare | --collect [--transfer]] [--agent-model NAME] --out DIR
    nefi scientist-report RESULTS_DIR
    nefi scientist-transfer RUN_DIR [--task NAME|DIR] [--out DIR] [--per-scan a,b|all]
                            [--device D] [--budget B] [--seed S] [--size S] [--timeout S]

    nefi scientist-session-init TASK_DIR --out RUN_DIR [--rounds N] [--budget B] [--seed S]
                                [--evidence full|misfit_only] [--no-images] [--timeout S]
                                [--agent-model NAME]
    nefi scientist-session-inspect RUN_DIR
    nefi scientist-session-propose RUN_DIR MODEL_FILE [--note "hypothesis"]
    nefi scientist-session-experiment RUN_DIR v1 [v2 v3] [--parallel] [--timeout S]
    nefi scientist-session-screen RUN_DIR v1 [--candidates blur,slices,...]
    nefi scientist-session-polish RUN_DIR v3 [--budget thorough] [--restarts 2] [--timeout S]
                                  [--sequential]
    nefi scientist-session-compare RUN_DIR
    nefi scientist-session-finish RUN_DIR v1 --summary "…" --physics "…" [--agent-model NAME]

The session commands print JSON (``compare`` adds a markdown table), never prompt, never use
colour, and can be repeated safely; exit codes: 0 success, 1 rejected model file or failed
experiment, 2 refused or bad arguments. They respect the session's evidence mode: with
``--evidence misfit_only`` nothing they print reveals the hold-out, the residual structure, the
score or the acceptance. The benchmark commands call :mod:`nefi.scientist.bench.commands`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .llm import DEFAULT_MODEL, make_backend
from .loop import Scientist, ScientistConfig
from .notebook import markdown_table
from .session import (
    POLISH_BUDGET,
    POLISH_RESTARTS,
    SESSION_FILE,
    Session,
    SessionConfig,
    compare_markdown,
)
from .task import Task


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=1, ensure_ascii=False, default=str))


def _str_or_int(b: str | int | None) -> str | int | None:
    """``None`` for empty values, an int for digit strings, the string otherwise."""
    if b is None or b == "":
        return None
    if isinstance(b, int):
        return b
    return int(b) if str(b).isdigit() else str(b)


def _split(text: str | None) -> list[str] | None:
    if text is None:
        return None
    from ..cli import split_list

    return split_list(text) or None


# =============================================================================================
# API-driven investigation
# =============================================================================================
def cmd_run(
    task_dir: str,
    model: str | None = None,
    rounds: int | None = None,
    out: str | None = None,
    run_dir: str | None = None,
    mock: bool = False,
    script: str | None = None,
    replay: str | None = None,
    no_images: bool = False,
    evidence: str = "full",
    budget: str | None = None,
    seed: int | None = None,
    device: str | None = None,
    no_holdout: bool = False,
    effort: str | None = None,
    max_tokens: int | None = None,
    max_wall_clock: float | None = None,
    verbose: bool = False,
) -> int:
    """Let a language model discover the forward model of the task in ``task_dir``."""
    import nefi

    nefi.enable_logging(20 if verbose else 30)
    task = Task.load(task_dir, hidden=False)
    cfg = ScientistConfig(
        model=model or DEFAULT_MODEL,
        max_rounds=int(rounds or 6),
        images=not no_images,
        evidence=evidence or "full",
        seed=int(seed or 0),
        device=device or "auto",
        holdout=not no_holdout,
        effort=effort or "high",
        budget=_str_or_int(budget),
        max_tokens=max_tokens,
        max_wall_clock=max_wall_clock,
        out=out or "runs/scientist",
        run_dir=run_dir,
    )
    backend = make_backend(
        cfg.model,
        mock=(script or True) if (mock or script) else False,
        replay=replay,
        effort=cfg.effort,
        temperature=cfg.temperature,
    )
    outcome = Scientist(task, backend, cfg).run()
    b = outcome.best_evidence
    print(
        f"nefi scientist-run · task {outcome.task} · {outcome.backend} · stop {outcome.stop_reason}"
        f" · {outcome.rounds} of {outcome.max_rounds} experiments · {outcome.seconds:.1f} s"
    )
    rows = [p.summary_row("full") for p in outcome.packets]
    if rows:
        cols = ["model_id", "ok", "chi_fit", "chi_holdout", "structure", "score", "accepted"]
        print(markdown_table(rows, cols))
    if b is not None:
        params = ", ".join(f"{k} = {v:.4g}" for k, v in b.params.items()) or "no parameters"
        state = "accepted" if outcome.accepted else "not accepted"
        print(f"best: {outcome.best_model_id} ({state}, score {b.score:.3f}) · {params}")
    else:
        print("best: none (no experiment produced a fit)")
    if outcome.finish:
        print(f"discovered physics: {outcome.finish.get('discovered_physics')}")
    u = outcome.usage
    print(f"usage: {u.requests} requests, {u.total_tokens} tokens, ≈ ${u.cost_usd:.2f}")
    print(f"run directory: {outcome.run_dir} (notebook.md, transcript.jsonl, outcome.json)")
    return 0


# =============================================================================================
# benchmark (implemented in nefi.scientist.bench.commands)
# =============================================================================================
def _bench_commands() -> Any:
    try:
        from .bench import commands
    except ImportError as e:
        print(
            "nefi: error: the scientist benchmark is not available in this installation "
            f"(nefi.scientist.bench.commands could not be imported: {e})",
            file=sys.stderr,
        )
        return None
    return commands


def cmd_make_task(name: str, out: str, seed: int = 0) -> int:
    """Generate a hidden-physics benchmark task directory."""
    commands = _bench_commands()
    if commands is None:
        return 2
    print(commands.make_task(name, out, seed=int(seed or 0)))
    return 0


def cmd_bench(
    tasks: str | None = None,
    conditions: str | None = None,
    models: str | None = None,
    seeds: int | None = None,
    shard: str | None = None,
    out: str = "runs/scientist_bench",
    max_rounds: int | None = None,
    mock: bool = False,
    size: str | None = None,
    budget: str | None = None,
    prepare: bool = False,
    collect: bool = False,
    agent_model: str | None = None,
    transfer: bool = False,
) -> int:
    """Run the benchmark grid (tasks × conditions × models × seeds); ``prepare`` writes run
    directories for external agents instead, ``collect`` gathers their outcomes into a report,
    ``transfer`` adds the transfer test of every finished run of a real task."""
    commands = _bench_commands()
    if commands is None:
        return 2
    extra = {"transfer": True} if transfer else {}
    text = commands.bench(
        _split(tasks),
        _split(conditions),
        _split(models),
        None if seeds is None else int(seeds),
        shard,
        out,
        max_rounds,
        bool(mock),
        size=_str_or_int(size),  # "default" | "tiny"
        budget=_str_or_int(budget),
        prepare=bool(prepare),
        collect=bool(collect),
        agent_model=agent_model,
        **extra,
    )
    print(text)
    return 0


def cmd_transfer(
    run_dir: str,
    task: str | None = None,
    out: str | None = None,
    per_scan: str | None = None,
    device: str | None = None,
    budget: str | None = None,
    seed: int | None = None,
    size: str | None = None,
    timeout: float | None = None,
) -> int:
    """The transfer test of one finished run on a second recording of its instrument (JSON)."""
    commands = _bench_commands()
    if commands is None:
        return 2
    print(
        commands.transfer_cmd(
            run_dir,
            task=task,
            out=out,
            per_scan=per_scan,
            device=device,
            budget=_str_or_int(budget),
            seed=seed,
            size=_str_or_int(size),
            timeout=timeout,
        )
    )
    return 0


def cmd_report(results_dir: str) -> int:
    """Tables and figures of a benchmark results directory."""
    commands = _bench_commands()
    if commands is None:
        return 2
    print(commands.report(results_dir))
    return 0


# =============================================================================================
# external-agent sessions
# =============================================================================================
def cmd_session_init(
    task_dir: str,
    out: str,
    budget: str | None = None,
    seed: int | None = None,
    evidence: str = "full",
    rounds: int | None = None,
    device: str | None = None,
    no_holdout: bool = False,
    timeout: float | None = None,
    agent_model: str | None = None,
    no_images: bool = False,
    no_dry_run: bool = False,
) -> int:
    """Start a session in ``out`` for the task in ``task_dir`` (public files only);
    ``no_images`` records that figures are off (``PROTOCOL.md`` tells the agent so),
    ``no_dry_run`` registers proposals after the static check only."""
    existed = (Path(out) / SESSION_FILE).is_file()
    cfg = SessionConfig(
        max_rounds=int(rounds or 6),
        evidence=evidence or "full",
        images=not no_images,
        holdout=not no_holdout,
        seed=int(seed or 0),
        device=device or "auto",
        budget=_str_or_int(budget),
        experiment_timeout=float(timeout or 900.0),
        dry_run=not no_dry_run,
    )
    s = Session.create(task_dir, out, cfg, driver="external", agent_model=agent_model)
    _print_json(
        {
            "status": "exists" if existed else "created",
            "run_dir": str(s.run_dir),
            "task": s.state["task"]["name"],
            "protocol": str(s.run_dir / "PROTOCOL.md"),
            "config": s.state["config"],
            "agent_model": s.state.get("agent_model"),
            "experiments_left": s.rounds_left,
            "next": f"nefi scientist-session-inspect {s.run_dir}",
        }
    )
    return 0


def cmd_session_inspect(run_dir: str) -> int:
    """Print the data statistics of the session's task and write the thumbnails."""
    s = Session.open(run_dir)
    r = s.inspect()
    r["figures"] = {k: str(s.run_dir / v) for k, v in r.get("figures", {}).items()}
    _print_json(r)
    return 0


def cmd_session_propose(
    run_dir: str, model_file: str, note: str | None = None, no_dry_run: bool = False
) -> int:
    """Validate and register a model file (statically, then by a dry run of its forward in the
    sandbox unless ``no_dry_run``); exit code 1 when it is rejected."""
    s = Session.open(run_dir)
    path = Path(model_file)
    if not path.is_file():
        from ..errors import ConfigError

        raise ConfigError(f"model file {model_file} does not exist")
    res = s.propose(path.read_text(), note=note, dry_run=False if no_dry_run else None)
    d = res.to_dict()
    if res.ok and res.model_id:
        d["file"] = str(s.run_dir / s.state["models"][res.model_id]["file"])
        d["next"] = f"nefi scientist-session-experiment {s.run_dir} {res.model_id}"
    _print_json(d)
    return 0 if res.ok else 1


def _model_ids(model_ids: Any) -> list[str]:
    """Model ids from the command line: several arguments, comma-separated lists or both."""
    raw = [model_ids] if isinstance(model_ids, str) else list(model_ids or [])
    return [p for item in raw for p in str(item).replace(",", " ").split() if p]


def cmd_session_experiment(
    run_dir: str,
    model_ids: Any,
    timeout: float | None = None,
    parallel: bool = False,
) -> int:
    """Run registered models (up to three, each one experiment; concurrently with
    ``parallel``) and print their evidence; exit code 1 when a model failed."""
    s = Session.open(run_dir)
    ids = _model_ids(model_ids)
    mode = s.config.evidence
    if len(ids) == 1:
        res = s.experiment(ids[0], timeout=timeout)
        v = res.view(mode, absolute=True)
        v["status"] = s.status_line()
        _print_json(v)
        return 0 if res.packet.ok else 1
    results = s.experiments(ids, timeout=timeout, parallel=bool(parallel))
    out: dict[str, Any] = {"experiments": [r.view(mode, absolute=True) for r in results]}
    batch = next((r.batch for r in results if r.batch), None)
    if batch:
        out["batch"] = {k: batch.get(k) for k in ("models", "slots", "reason", "seconds")}
    out["status"] = s.status_line()
    _print_json(out)
    return 0 if all(r.packet.ok for r in results) else 1


def cmd_session_screen(run_dir: str, model_id: str, candidates: str | None = None) -> int:
    """Screen candidate corrections on the stored residual of a model (no experiment used):
    JSON, then a markdown table of the ranking."""
    from .screening import screen_markdown

    s = Session.open(run_dir)
    r = s.screen(model_id, _split(candidates))
    _print_json(r)
    print()
    print(screen_markdown(r))
    return 0


def cmd_session_polish(
    run_dir: str,
    model_id: str,
    budget: str | None = None,
    restarts: int | None = None,
    timeout: float | None = None,
    sequential: bool = False,
) -> int:
    """Rerun a model with a longer budget from several seeds (one experiment) and print the
    best run's evidence with the spread of the estimates; exit code 1 when every run failed."""
    s = Session.open(run_dir)
    res = s.polish(
        model_id,
        budget=_str_or_int(budget) or POLISH_BUDGET,
        restarts=POLISH_RESTARTS if restarts is None else int(restarts),
        timeout=timeout,
        parallel=not sequential,
    )
    v = res.view(s.config.evidence, absolute=True)
    v["status"] = s.status_line()
    _print_json(v)
    return 0 if res.packet.ok else 1


def cmd_session_compare(run_dir: str) -> int:
    """Print all experiments, best first (JSON, then a markdown table)."""
    s = Session.open(run_dir)
    r = s.compare()
    _print_json(r)
    print()
    print(compare_markdown(r))
    return 0


def cmd_session_finish(
    run_dir: str, model_id: str, summary: str, physics: str, agent_model: str | None = None
) -> int:
    """Close the session with the chosen model and write ``outcome.json``."""
    s = Session.open(run_dir)
    o = s.finish(model_id, summary, physics, agent_model=agent_model)
    _print_json(o.summary())
    return 0


__all__ = [
    "cmd_bench",
    "cmd_make_task",
    "cmd_report",
    "cmd_run",
    "cmd_transfer",
    "cmd_session_compare",
    "cmd_session_experiment",
    "cmd_session_finish",
    "cmd_session_init",
    "cmd_session_inspect",
    "cmd_session_polish",
    "cmd_session_propose",
    "cmd_session_screen",
]
