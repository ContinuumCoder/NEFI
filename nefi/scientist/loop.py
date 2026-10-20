"""The investigation loop: a language model proposes forward models, nefi tests them.

``Scientist(task, backend, config).run() -> Outcome`` drives a :class:`~nefi.scientist.session.
Session` through a tool-using language model::

    INSPECT      inspect_data               statistics, noise, spectrum, thumbnails
    HYPOTHESIZE  propose_model(source)      validated model file (retries on errors)
    EXPERIMENT   run_experiment(model_id)   inversion with hold-out -> evidence packet
                 run_experiment(model_ids)  up to three models in one call (concurrently)
                 polish_model(model_id)     longer budget, several seeds -> uncertainty
    ANALYZE      the model reads the packet, screens the residual (screen_residual, free) and
                 revises (back to HYPOTHESIZE) or finishes
    FINISH       finish(model_id, summary, discovered_physics)

It stops when the agent finishes, when ``max_rounds`` experiments are spent or the best model is
accepted and the last revision improved the score by no more than 2 % (the agent is then asked to
finish, with one more turn; when experiments are left it may polish the chosen model in that
turn and then gets one more turn to finish), after more than ``max_validation_retries`` invalid
proposals in a row, or when the token / wall-clock / turn budgets run out. The conversation is
append-only (the
system prompt and tool definitions never change, assistant turns are kept verbatim), every step
is recorded in the session's notebook and transcript, and the run directory is the same as an
external agent's. After every tool round a status line names the experiments used and the best
model so far with the rule that chose it (the accepted model with the lowest score, else the
lowest score; with ``misfit_only`` evidence the model whose χ_fit is closest to 1).

Example::

    from nefi.scientist import Scientist, ScientistConfig, Task
    from nefi.scientist.llm import AnthropicBackend

    task = Task.load("tasks/camera_blur", hidden=False)
    outcome = Scientist(task, AnthropicBackend("claude-opus-5-5"), ScientistConfig()).run()
    print(outcome.best_model_id, outcome.accepted, outcome.notebook_path)
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from . import prompts
from .llm import DEFAULT_MODEL, LLMBackend, LLMError, Usage, make_backend
from .session import Outcome, Session, SessionConfig, default_run_dir
from .task import Task
from .tools import ToolBox, error_result

log = logging.getLogger("nefi.scientist")

#: stage of the investigation entered by each tool (an experiment leads to ANALYZE)
STAGES = {
    "inspect_data": "INSPECT",
    "propose_model": "HYPOTHESIZE",
    "run_experiment": "EXPERIMENT",
    "polish_model": "EXPERIMENT",
    "screen_residual": "ANALYZE",
    "compare_models": "ANALYZE",
    "finish": "FINISH",
}


@dataclass
class ScientistConfig:
    """Settings of :class:`Scientist` (the benchmark's conditions are these flags).

    Args:
        model: language-model id (default ``"claude-opus-5-5"``).
        max_rounds: experiments allowed (``1`` = one shot).
        images: send figures to the model.
        evidence: ``"full"`` or ``"misfit_only"`` (no hold-out, residual structure or score).
        temperature: sampling temperature, sent only when set (current models fix it).
        seed: seed of every inversion.
        device: ``"auto"`` or a device for the inversions.
        holdout: hold out the task's hold-out entries.
        effort: the model's effort level (``"low" … "max"``).
        budget: replaces the task's nefi budget per experiment.
        max_tokens: total token budget of the run (all requests; ``None`` = unlimited).
        max_wall_clock: wall-clock budget in seconds (``None`` = unlimited).
        max_output_tokens: output limit of one model turn.
        experiment_timeout: wall-clock limit of one experiment (s).
        max_validation_retries: invalid proposals in a row tolerated before stopping.
        improvement_stop: relative score improvement below which an accepted best model ends
            the loop.
        max_turns: model turns allowed (default ``4 · max_rounds + 12``).
        out: root of run directories (``out/<task>/<timestamp>``).
        run_dir: exact run directory (overrides ``out``).
        memory_mb: address-space limit of an experiment on CPU.
        dry_run: evaluate the forward of each new model file once in the sandbox before it is
            registered (:meth:`~nefi.scientist.session.Session.propose`).
    """

    model: str = DEFAULT_MODEL
    max_rounds: int = 6
    images: bool = True
    evidence: str = "full"
    temperature: float | None = None
    seed: int = 0
    device: str = "auto"
    holdout: bool = True
    effort: str | None = "high"
    budget: str | int | None = None
    max_tokens: int | None = None
    max_wall_clock: float | None = None
    max_output_tokens: int = 32000
    experiment_timeout: float = 900.0
    max_validation_retries: int = 3
    improvement_stop: float = 0.02
    max_turns: int | None = None
    out: str = "runs/scientist"
    run_dir: str | None = None
    memory_mb: float | None = None
    dry_run: bool = True

    def session_config(self) -> SessionConfig:
        return SessionConfig(
            max_rounds=self.max_rounds,
            evidence=self.evidence,
            images=self.images,
            holdout=self.holdout,
            seed=self.seed,
            device=self.device,
            budget=self.budget,
            experiment_timeout=self.experiment_timeout,
            memory_mb=self.memory_mb,
            dry_run=self.dry_run,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ScientistConfig:
        names = {f.name for f in fields(ScientistConfig)}
        return ScientistConfig(**{k: v for k, v in d.items() if k in names})


class Scientist:
    """A language model that discovers the forward model of ``task`` with nefi.

    Args:
        task: the task (only its public part is used; a task directory path also works).
        backend: an :class:`~nefi.scientist.llm.LLMBackend`; default: the Anthropic backend
            for ``config.model``.
        config: :class:`ScientistConfig`.
    """

    def __init__(
        self,
        task: Task | str | Path,
        backend: LLMBackend | None = None,
        config: ScientistConfig | None = None,
    ) -> None:
        self.task = task if isinstance(task, Task) else Task.load(task, hidden=False)
        self.config = config or ScientistConfig()
        self.backend = backend
        self.session: Session | None = None
        self.messages: list[dict[str, Any]] = []
        self.usage = Usage()

    def run(self) -> Outcome:
        """Run the investigation and return its :class:`~nefi.scientist.session.Outcome`."""
        cfg = self.config
        backend = self.backend or make_backend(
            cfg.model, effort=cfg.effort, temperature=cfg.temperature
        )
        run_dir = Path(cfg.run_dir) if cfg.run_dir else default_run_dir(cfg.out, self.task.name)
        session = Session.create(
            self.task.public(),
            run_dir,
            cfg.session_config(),
            driver="api",
            backend=getattr(backend, "name", type(backend).__name__),
            meta={"scientist": {k: v for k, v in cfg.to_dict().items() if k != "run_dir"}},
            agent_model=getattr(backend, "model", None) or getattr(backend, "name", None),
        )
        self.session = session
        tools = ToolBox(session, images=cfg.images, evidence=cfg.evidence)
        try:
            stop = self._loop(backend, session, tools)
        except KeyboardInterrupt:
            session.close("interrupted", usage=self.usage)
            raise
        return session.close(stop, usage=self.usage)

    def _loop(self, backend: LLMBackend, session: Session, tools: ToolBox) -> str:
        cfg = self.config
        system = prompts.system_prompt()
        schemas = tools.schemas()
        task_text = prompts.task_prompt(
            session.task.summary(),
            max_rounds=cfg.max_rounds,
            evidence=cfg.evidence,
            images=cfg.images,
            budget=cfg.budget,
            timeout=cfg.experiment_timeout,
        )
        self.messages = [{"role": "user", "content": task_text}]
        session.transcript.log("task_prompt", text=task_text)
        t0 = time.time()
        max_turns = cfg.max_turns or (4 * cfg.max_rounds + 12)
        finalize: str | None = None
        polished_late = False  # a polish was run after the request to finish
        no_tool = 0
        stage = "START"

        def enter(new: str, turn: int) -> None:
            nonlocal stage
            if new != stage:
                session.transcript.log("stage", turn=turn, stage=new, previous=stage)
                stage = new

        for turn in range(max_turns):
            if cfg.max_tokens and self.usage.total_tokens >= cfg.max_tokens:
                return "token_budget"
            if cfg.max_wall_clock and time.time() - t0 >= cfg.max_wall_clock:
                return "wall_clock"
            session.transcript.log(
                "llm_request",
                turn=turn,
                backend=getattr(backend, "name", None),
                n_messages=len(self.messages),
                max_tokens=cfg.max_output_tokens,
            )
            try:
                c = backend.complete(
                    system=system,
                    messages=self.messages,
                    tools=schemas,
                    max_tokens=cfg.max_output_tokens,
                )
            except LLMError as e:
                session.transcript.log("llm_error", turn=turn, error=str(e))
                log.error("model request failed: %s", e)
                return f"backend_error: {str(e)[:200]}"
            self.usage.add(c.usage)
            session.record_usage(self.usage)
            session.transcript.log("llm_response", turn=turn, completion=c.to_dict())
            session.note_agent(c.text, c.thinking)
            self.messages.append({"role": "assistant", "content": c.content})
            if c.stop_reason == "refusal":
                session.transcript.log("refusal", turn=turn, details=c.stop_details)
                return "refusal"
            if not c.tool_calls:
                if finalize:
                    return finalize
                no_tool += 1
                if no_tool > 2:
                    return "no_tool_call"
                self.messages.append({"role": "user", "content": prompts.nudge(c.stop_reason)})
                continue
            no_tool = 0
            blocks: list[dict[str, Any]] = []
            finished = ran = polished = False
            # after a converged request to finish, one polish of the chosen model is welcome
            late_polish = finalize == "converged" and not polished_late and session.rounds_left > 0
            for call in c.tool_calls:
                session.transcript.log(
                    "tool_call", turn=turn, call_id=call.id, name=call.name, input=call.input
                )
                if c.stop_reason == "max_tokens":
                    r = error_result(
                        "the reply was cut off at the output limit before this call was "
                        "complete; send it again, more concisely"
                    )
                else:
                    r = tools.handle(
                        call,
                        finish_only=finalize is not None,
                        allow=("polish_model",) if late_polish and not polished else (),
                        stop_reason=finalize or "finished",
                        usage=self.usage,
                    )
                    polished = polished or (call.name == "polish_model" and r.experiment)
                session.transcript.log(
                    "tool_result",
                    turn=turn,
                    call_id=call.id,
                    name=call.name,
                    is_error=r.is_error,
                    images=r.images,
                    data=r.data,
                )
                blocks.append(r.block(call.id))
                finished = finished or r.finished
                ran = ran or r.experiment
                if (not r.is_error or r.experiment) and call.name in STAGES:
                    enter(STAGES[call.name], turn)
                    if r.experiment:
                        enter("ANALYZE", turn)
            if finished:
                return finalize or "finished"
            if finalize and not (late_polish and polished):
                return finalize
            if finalize:  # the chosen model was polished: one more turn to finish
                polished_late = True
                blocks.append({"type": "text", "text": session.status_line()})
                blocks.append(
                    {"type": "text", "text": prompts.finish_request(prompts.polished_reason())}
                )
                self.messages.append({"role": "user", "content": blocks})
                continue
            if session.consecutive_invalid > cfg.max_validation_retries:
                return "invalid_models"
            reason = None
            if session.rounds_used >= cfg.max_rounds:
                finalize, reason = "rounds", prompts.rounds_reason(cfg.max_rounds)
            elif ran and cfg.evidence == "full" and session.converged(cfg.improvement_stop):
                finalize, reason = "converged", prompts.converged_reason()
            blocks.append({"type": "text", "text": session.status_line()})
            if reason:
                polish = finalize == "converged" and session.rounds_left > 0
                blocks.append(
                    {"type": "text", "text": prompts.finish_request(reason, polish=polish)}
                )
            self.messages.append({"role": "user", "content": blocks})
        return "max_turns"


def run_task(
    task: Task | str | Path,
    backend: LLMBackend | None = None,
    config: ScientistConfig | None = None,
    **overrides: Any,
) -> Outcome:
    """One-call investigation: ``Scientist(task, backend, config with overrides).run()``.

    Example::

        outcome = run_task("tasks/camera_blur", MockBackend(), max_rounds=2, budget="quick")
    """
    cfg = config or ScientistConfig()
    if overrides:
        cfg = ScientistConfig.from_dict({**cfg.to_dict(), **overrides})
    return Scientist(task, backend, cfg).run()


__all__ = ["Outcome", "Scientist", "ScientistConfig", "run_task"]
