"""A persisted investigation: the run directory that the API loop and external agents both drive.

A :class:`Session` owns one run directory and implements the five steps of the protocol —
:meth:`~Session.inspect`, :meth:`~Session.propose`, :meth:`~Session.experiment`,
:meth:`~Session.compare`, :meth:`~Session.finish` — with the same evidence, notebook and
transcript whoever calls them: :class:`~nefi.scientist.loop.Scientist` (a language model through
an API) or a coding agent through the ``nefi scientist-session-*`` commands. Every step is
idempotent (proposing the same file returns the same id, running a model twice returns the
stored evidence, finishing twice with the same arguments returns the same outcome), state is
written atomically, and concurrent commands on one directory are serialized with a file lock.

Run directory::

    RUN_DIR/
      session.json        state: task digest, settings, models, experiments, best, closed
      PROTOCOL.md         protocol, nefi cheat sheet, commands and the task brief
      task/               public task files (task.yaml, data.npz); hidden files never copied
      models/v1.py …      registered model files
      evidence/v1.json …  evidence packets (paths relative to RUN_DIR)
      figures/            data_*.png thumbnails; v1_panel.png, v1_residual_spectrum.png, …
      experiments/v1/ …   sandbox working directories (job, logs, recon.npz)
      notebook.md         lab notebook
      transcript.jsonl    event log
      outcome.json        written when the session closes (:class:`Outcome`)

The evidence mode is respected everywhere an agent can look. With ``evidence="misfit_only"``
the notebook, the transcript, ``session.json``, the printed results and the status lines hold
only the agent-visible fields (:meth:`EvidencePacket.agent_view`), ``figures/`` holds only the
data thumbnails and ``v1_panel_misfit.png``, and the full-evidence figures go to
``evidence/figures_full/``. ``evidence/*.json``, ``experiments/`` and ``outcome.json`` keep the
full evidence for the benchmark; ``PROTOCOL.md`` tells the agent not to read them.

Example::

    s = Session.create("tasks/camera_blur", "runs/blur-agent", SessionConfig(max_rounds=4))
    s.inspect()
    r = s.propose(open("drafts/m1.py").read(), note="literal model")
    packet = s.experiment(r.model_id).packet
    outcome = s.finish(r.model_id, summary="...", physics="...")
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from ..errors import ConfigError, NefiError
from . import prompts
from .evidence import (
    EVIDENCE_MODES,
    IMPROVEMENT_STOP,
    EvidencePacket,
    best_packet,
    data_summary,
    plot_data,
    rank_packets,
)
from .llm import Usage
from .model_spec import ModelSpec, check_source, noise_label
from .notebook import Notebook, Transcript, markdown_table, now_iso
from .sandbox import SandboxLimits
from .sandbox import run as sandbox_run
from .task import PUBLIC_FILES, Task, copy_public

SESSION_FORMAT = 1
SESSION_FILE = "session.json"
PROTOCOL_FILE = "PROTOCOL.md"
OUTCOME_FILE = "outcome.json"
NOTEBOOK_FILE = "notebook.md"
TRANSCRIPT_FILE = "transcript.jsonl"
LOCK_FILE = ".session.lock"
#: figures written to ``figures/`` in each evidence mode (the rest go to ``evidence/figures_full``)
AGENT_FIGURES: dict[str, tuple[str, ...]] = {
    "full": ("panel", "panel_misfit", "residual_spectrum", "fit_curve"),
    "misfit_only": ("panel_misfit",),
}
#: the figures the agent is shown in each evidence mode (notebook, tool results, commands)
SHOWN_FIGURES: dict[str, tuple[str, ...]] = {
    "full": ("panel", "residual_spectrum", "fit_curve"),
    "misfit_only": ("panel_misfit",),
}
FULL_FIGURES_DIR = "evidence/figures_full"
#: how ``compare`` orders the experiments in each evidence mode
RANKINGS: dict[str, str] = {
    "full": "accepted models first, each group by score (lower is better)",
    "misfit_only": "χ_fit closest to 1 (|ln χ_fit| + 0.02 per parameter)",
}
_ID = re.compile(r"^(?:model_)?v?(\d+)(?:\.py)?$", re.IGNORECASE)


class SessionError(NefiError, RuntimeError):
    """A session step was refused (unknown model, no experiments left, session closed, …)."""


# =============================================================================================
# settings and results
# =============================================================================================
@dataclass
class SessionConfig:
    """Settings of one investigation.

    Args:
        max_rounds: experiments allowed.
        evidence: ``"full"`` or ``"misfit_only"`` (the agent sees only the fit on the fitted
            entries; everything is still computed and logged).
        images: send figures to a language model (figures are always written to disk).
        holdout: hold the task's hold-out entries out of every fit.
        seed: seed of every inversion.
        device: ``"auto"`` (``NEFI_DEVICE``, else CUDA when available, else CPU) or a device.
        budget: replaces the task's nefi budget of each experiment.
        experiment_timeout: wall-clock limit of one experiment (s).
        memory_mb: address-space limit of an experiment on CPU (``None``: no limit).
    """

    max_rounds: int = 6
    evidence: str = "full"
    images: bool = True
    holdout: bool = True
    seed: int = 0
    device: str = "auto"
    budget: str | int | None = None
    experiment_timeout: float = 900.0
    memory_mb: float | None = None

    def __post_init__(self) -> None:
        if self.evidence not in EVIDENCE_MODES:
            raise ConfigError(f"evidence must be one of {EVIDENCE_MODES}, got {self.evidence!r}")
        if int(self.max_rounds) < 1:
            raise ConfigError(f"max_rounds must be >= 1, got {self.max_rounds}")
        self.max_rounds = int(self.max_rounds)
        if isinstance(self.budget, str) and self.budget.isdigit():
            self.budget = int(self.budget)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Mapping[str, Any] | None) -> SessionConfig:
        names = {f.name for f in fields(SessionConfig)}
        return SessionConfig(**{k: v for k, v in dict(d or {}).items() if k in names})


@dataclass
class ProposeResult:
    """Result of :meth:`Session.propose`."""

    ok: bool
    model_id: str | None = None
    spec: ModelSpec | None = None
    errors: list[str] = field(default_factory=list)
    duplicate_of: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"ok": self.ok}
        if self.ok and self.spec is not None:
            d.update(self.spec.summary())
            d["model_id"] = self.model_id
            if self.duplicate_of:
                d["note"] = f"identical to {self.duplicate_of}; no new model was registered"
        else:
            d["errors"] = list(self.errors)
        return d


@dataclass
class ExperimentResult:
    """Result of :meth:`Session.experiment` (paths in the packet are relative to the run)."""

    packet: EvidencePacket
    cached: bool
    run_dir: Path

    def figure_paths(self, mode: str = "full") -> dict[str, Path]:
        """Absolute paths of the figures the agent may see in ``mode``."""
        keys = SHOWN_FIGURES.get(mode, SHOWN_FIGURES["misfit_only"])
        return {k: self.run_dir / self.packet.figures[k] for k in keys if k in self.packet.figures}

    def view(self, mode: str = "full", absolute: bool = False) -> dict[str, Any]:
        """The agent view of the packet plus its figure paths."""
        v = self.packet.agent_view(mode)
        figs = self.figure_paths(mode)
        v["figures"] = {
            k: str(p) if absolute else str(p.relative_to(self.run_dir)) for k, p in figs.items()
        }
        if self.cached:
            v["note"] = "this model was already run; the stored evidence is returned"
        return v


@dataclass
class Outcome:
    """The result of an investigation (``outcome.json``), whoever drove it.

    Attributes:
        task: task name.
        run_dir: the run directory.
        driver: ``"api"`` (a language model through :class:`~nefi.scientist.loop.Scientist`)
            or ``"external"`` (a coding agent through the session commands).
        backend: the language-model backend (``"anthropic:claude-opus-5-5"``, ``"mock"``, …).
        agent_model: the agent that drove the investigation (model id, or a name given to the
            session commands).
        stop_reason: why the investigation ended (``finished``, ``converged``, ``rounds``, …).
        best_model_id, best_source, best_evidence: the best model on the full evidence — the
            accepted model with the lowest score, else the lowest score.
        accepted: the best model satisfies the acceptance rule.
        finish: ``{"model_id", "summary", "discovered_physics"}`` of the final call, if any.
        packets: evidence of every experiment, in order.
        models: registry of the proposed models (hypothesis, note, file, parameters, …).
        rounds, max_rounds: experiments run and allowed.
        usage: language-model tokens and cost estimate (zero for external drivers).
        seconds: wall-clock time since the session was initialized; compute_seconds: time spent
            in the inversions themselves.
        active_seconds: wall-clock time of all experiments (sandbox start to evidence).
        agent_seconds: wall-clock time from the agent's first command to the end of the session
            (``None`` when no command ran).
        config: the settings of the investigation.
    """

    task: str
    run_dir: Path
    driver: str
    backend: str | None
    stop_reason: str
    best_model_id: str | None
    best_source: str | None
    best_evidence: EvidencePacket | None
    accepted: bool
    finish: dict[str, Any] | None
    packets: list[EvidencePacket]
    models: dict[str, dict[str, Any]]
    rounds: int
    max_rounds: int
    usage: Usage
    seconds: float
    compute_seconds: float
    config: dict[str, Any]
    created: str
    finished: str | None
    notebook_path: Path
    transcript_path: Path
    agent_model: str | None = None
    active_seconds: float = 0.0
    agent_seconds: float | None = None
    format: int = SESSION_FORMAT

    @property
    def best_recon(self) -> Path | None:
        """``recon.npz`` of the best model (field, prediction, data, residual, masks)."""
        if self.best_evidence is None or not self.best_evidence.recon:
            return None
        return self.run_dir / self.best_evidence.recon

    @property
    def chosen_model_id(self) -> str | None:
        """The model named in ``finish`` (else the best one)."""
        return (self.finish or {}).get("model_id") or self.best_model_id

    def path(self, rel: str | Path) -> Path:
        """A run-directory-relative path made absolute."""
        return self.run_dir / rel

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "task": self.task,
            "driver": self.driver,
            "backend": self.backend,
            "stop_reason": self.stop_reason,
            "best_model_id": self.best_model_id,
            "best_source": self.best_source,
            "best_evidence": None if self.best_evidence is None else self.best_evidence.to_dict(),
            "accepted": self.accepted,
            "finish": self.finish,
            "packets": [p.to_dict() for p in self.packets],
            "models": self.models,
            "rounds": self.rounds,
            "max_rounds": self.max_rounds,
            "usage": self.usage.to_dict(),
            "seconds": self.seconds,
            "compute_seconds": self.compute_seconds,
            "active_seconds": self.active_seconds,
            "agent_seconds": self.agent_seconds,
            "config": self.config,
            "created": self.created,
            "finished": self.finished,
            "notebook_path": NOTEBOOK_FILE,
            "transcript_path": TRANSCRIPT_FILE,
            "agent_model": self.agent_model,
        }

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path is not None else self.run_dir / OUTCOME_FILE
        _write_json(p, self.to_dict())
        return p

    @staticmethod
    def from_dict(d: Mapping[str, Any], run_dir: str | Path) -> Outcome:
        """Rebuild an outcome; ``active_seconds`` / ``agent_seconds`` missing from an older
        ``outcome.json`` are recovered from ``session.json`` and ``transcript.jsonl`` of
        ``run_dir`` when they exist."""
        run_dir = Path(run_dir)
        best = d.get("best_evidence")
        active, agent = d.get("active_seconds"), d.get("agent_seconds")
        if "active_seconds" not in d or "agent_seconds" not in d:
            legacy_active, legacy_agent = _recorded_times(run_dir)
            active = legacy_active if "active_seconds" not in d else active
            agent = legacy_agent if "agent_seconds" not in d else agent
        return Outcome(
            task=d["task"],
            run_dir=run_dir,
            driver=d.get("driver", "api"),
            backend=d.get("backend"),
            stop_reason=d.get("stop_reason", ""),
            best_model_id=d.get("best_model_id"),
            best_source=d.get("best_source"),
            best_evidence=None if best is None else EvidencePacket.from_dict(best),
            accepted=bool(d.get("accepted")),
            finish=d.get("finish"),
            packets=[EvidencePacket.from_dict(p) for p in d.get("packets") or []],
            models=dict(d.get("models") or {}),
            rounds=int(d.get("rounds", 0)),
            max_rounds=int(d.get("max_rounds", 0)),
            usage=Usage.from_dict(d.get("usage")),
            seconds=float(d.get("seconds", 0.0)),
            compute_seconds=float(d.get("compute_seconds", 0.0)),
            config=dict(d.get("config") or {}),
            created=d.get("created", ""),
            finished=d.get("finished"),
            notebook_path=run_dir / d.get("notebook_path", NOTEBOOK_FILE),
            transcript_path=run_dir / d.get("transcript_path", TRANSCRIPT_FILE),
            agent_model=d.get("agent_model"),
            active_seconds=float(active or 0.0),
            agent_seconds=None if agent is None else float(agent),
            format=int(d.get("format", SESSION_FORMAT)),
        )

    @staticmethod
    def load(path: str | Path) -> Outcome:
        """Read ``outcome.json`` (or the run directory that holds it)."""
        p = Path(path)
        if p.is_dir():
            p = p / OUTCOME_FILE
        return Outcome.from_dict(json.loads(p.read_text()), p.parent)

    @property
    def evidence_mode(self) -> str:
        """The evidence mode the agent worked with (``"full"`` or ``"misfit_only"``)."""
        mode = str(self.config.get("evidence") or "full")
        return mode if mode in EVIDENCE_MODES else "full"

    def summary(self, mode: str | None = None) -> dict[str, Any]:
        """Compact JSON summary (printed by the commands).

        ``mode`` defaults to the session's evidence mode. With ``"misfit_only"`` the summary
        holds only what the agent saw: no hold-out χ, residual structure, score or acceptance,
        and the best model is the one whose χ_fit is closest to 1 (``best_rule`` names the rule
        either way).
        """
        mode = mode or self.evidence_mode
        times = {
            "seconds": round(self.seconds, 2),
            "agent_seconds": None if self.agent_seconds is None else round(self.agent_seconds, 2),
            "active_seconds": round(self.active_seconds, 2),
        }
        head = {
            "task": self.task,
            "driver": self.driver,
            "backend": self.backend,
            "stop_reason": self.stop_reason,
        }
        tail = {
            "rounds": self.rounds,
            "max_rounds": self.max_rounds,
            "usage": self.usage.to_dict(),
            **times,
            "agent_model": self.agent_model,
            "outcome": str(self.run_dir / OUTCOME_FILE),
            "notebook": str(self.notebook_path),
        }
        if mode == "misfit_only":
            best, rule = best_packet(self.packets, "misfit_only")
            chosen_id = (self.finish or {}).get("model_id") or (best.model_id if best else None)
            chosen = next((p for p in self.packets if p.model_id == chosen_id and p.ok), None)
            return {
                **head,
                "chosen_model_id": chosen_id,
                "chi_fit": None if chosen is None else _num(chosen.chi_fit),
                "params": {} if chosen is None else {k: _num(v) for k, v in chosen.params.items()},
                "best_model_id": None if best is None else best.model_id,
                "best_rule": rule,
                **tail,
            }
        b = self.best_evidence
        _, rule = best_packet(self.packets, "full")
        return {
            **head,
            "best_model_id": self.best_model_id,
            "best_rule": rule,
            "accepted": self.accepted,
            "score": None if b is None else _num(b.score),
            "chi_holdout": None if b is None else _num(b.chi_holdout),
            "structure": None if b is None else _num(b.structure),
            "params": {} if b is None else {k: _num(v) for k, v in b.params.items()},
            "chosen_model_id": self.chosen_model_id,
            **tail,
        }


# =============================================================================================
# helpers
# =============================================================================================
def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return float(f"{x:.4g}") if math.isfinite(x) else None


def _fmt(v: Any) -> str:
    x = _num(v)
    return "–" if x is None else f"{x:.4g}"


def _write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


#: transcript events that mark a command of the agent (``agent_seconds`` of older outcomes)
_COMMAND_EVENTS = ("inspect", "propose", "experiment_start", "experiment", "finish", "tool_call")


def _recorded_times(run_dir: Path) -> tuple[float, float | None]:
    """``(active_seconds, agent_seconds)`` from the records of a run directory, for outcomes
    written before these fields existed: the experiments' wall-clock seconds in
    ``session.json`` and the time from the first command to the close (``session.json``, else
    ``transcript.jsonl``)."""
    active, agent = 0.0, None
    try:
        state = json.loads((run_dir / SESSION_FILE).read_text())
        active = sum(float(e.get("seconds") or 0.0) for e in state.get("experiments", []))
        first, end = state.get("first_command_ts"), state.get("finished_ts")
        if first is not None and end is not None:
            agent = max(0.0, float(end) - float(first))
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    if agent is None:
        try:
            events = Transcript.read(run_dir / TRANSCRIPT_FILE)
        except (OSError, ValueError):
            events = []
        starts = [float(e["t"]) for e in events if e.get("event") in _COMMAND_EVENTS and "t" in e]
        ends = [float(e["t"]) for e in events if e.get("event") == "close" and "t" in e]
        if starts and ends:
            agent = max(0.0, ends[-1] - min(starts))
    return active, agent


def task_digest(task: Task) -> str:
    """Content hash of a task's public part (metadata, data and mask)."""
    h = hashlib.sha256()
    meta = task.public().to_yaml_dict()
    h.update(json.dumps(meta, sort_keys=True, default=str).encode())
    for t in (task.data.y, task.data.mask):
        if t is not None:
            a = t.detach().cpu().contiguous()
            h.update(str(tuple(a.shape)).encode() + str(a.dtype).encode())
            h.update(a.numpy().tobytes())
    return h.hexdigest()


def normalize_model_id(model_id: Any) -> str:
    """``"v1"`` for ``"v1"``, ``"V1"``, ``"1"``, ``"model_v1"``, ``"v1.py"``, …

    Example::

        assert normalize_model_id("model_v3.py") == "v3"
    """
    m = _ID.match(str(model_id).strip())
    if not m:
        raise SessionError(f"{model_id!r} is not a model id; ids look like v1, v2, …")
    return f"v{int(m.group(1))}"


class _FileLock:
    """Re-entrant exclusive lock on a file (POSIX ``flock``; a no-op elsewhere)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.depth = 0
        self._fh: Any = None

    def acquire(self) -> bool:
        """Returns True when this call took the lock (outermost level)."""
        self.depth += 1
        if self.depth > 1:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a+")  # noqa: SIM115 - held until release
        try:
            import fcntl

            fcntl.flock(self._fh, fcntl.LOCK_EX)
        except ImportError:  # pragma: no cover - non-POSIX
            pass
        return True

    def release(self) -> None:
        self.depth -= 1
        if self.depth == 0 and self._fh is not None:
            try:
                import fcntl

                fcntl.flock(self._fh, fcntl.LOCK_UN)
            except ImportError:  # pragma: no cover
                pass
            self._fh.close()
            self._fh = None


# =============================================================================================
# session
# =============================================================================================
class Session:
    """One investigation in a run directory (see the module docstring).

    Use :meth:`create` to start (or idempotently re-open) a session and :meth:`open` to attach
    to an existing one.
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir).resolve()
        if not (self.run_dir / SESSION_FILE).is_file():
            raise SessionError(f"{self.run_dir} is not a session directory (no {SESSION_FILE})")
        self._lock = _FileLock(self.run_dir / LOCK_FILE)
        self.state: dict[str, Any] = {}
        self._reload()
        self.notebook = Notebook(self.run_dir / NOTEBOOK_FILE)
        self.transcript = Transcript(self.run_dir / TRANSCRIPT_FILE, t0=self.state["created_ts"])
        self._task: Task | None = None

    # ---- construction ----------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        task: Task | str | Path,
        run_dir: str | Path,
        config: SessionConfig | Mapping[str, Any] | None = None,
        *,
        driver: str = "external",
        backend: str | None = None,
        meta: Mapping[str, Any] | None = None,
        agent_model: str | None = None,
    ) -> Session:
        """Start a session in ``run_dir`` (created) for ``task`` (a :class:`Task` or a task
        directory; only its public part is used).

        Calling it again with the same task and settings re-opens the session; different ones
        raise :class:`SessionError`. ``agent_model`` names the agent that drives the session
        (``outcome.json`` reports it as ``"agent_model"``).
        """
        cfg = config if isinstance(config, SessionConfig) else SessionConfig.from_dict(config)
        run_dir = Path(run_dir).resolve()
        src_dir = None if isinstance(task, Task) else Path(task)
        public = (task if isinstance(task, Task) else Task.load(src_dir, hidden=False)).public()
        digest = task_digest(public)
        if (run_dir / SESSION_FILE).is_file():
            s = cls(run_dir)
            if s.state["task"]["digest"] != digest:
                raise SessionError(
                    f"{run_dir} already holds a session for another task "
                    f"({s.state['task']['name']!r}); choose a new run directory"
                )
            known = s.state.get("agent_model")
            if agent_model and known and agent_model != known:
                raise SessionError(
                    f"{run_dir} already holds a session of agent {known!r}; choose a new run "
                    "directory"
                )
            if s.state["config"] != cfg.to_dict():
                raise SessionError(
                    f"{run_dir} already holds a session for {public.name!r} with other settings "
                    f"({s.state['config']}); choose a new run directory"
                )
            return s
        run_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("models", "evidence", "figures", "experiments", "drafts"):
            (run_dir / sub).mkdir(exist_ok=True)
        if src_dir is not None:
            copy_public(src_dir, run_dir / "task")
        else:
            public.save(run_dir / "task", include_hidden=False)
        created_ts = time.time()
        state = {
            "format": SESSION_FORMAT,
            "task": {"name": public.name, "digest": digest, "dir": "task"},
            "driver": driver,
            "backend": backend,
            "agent_model": agent_model,
            "config": cfg.to_dict(),
            "meta": dict(meta or {}),
            "created": now_iso(),
            "created_ts": created_ts,
            "updated": now_iso(),
            "inspected": False,
            "models": {},
            "experiments": [],
            "best": None,
            "invalid_proposals": [],
            "consecutive_invalid": 0,
            "usage": Usage().to_dict(),
            "closed": False,
            "stop_reason": None,
            "finish": None,
            "finished": None,
            "first_command_ts": None,
        }
        _write_json(run_dir / SESSION_FILE, state)
        s = cls(run_dir)
        (run_dir / PROTOCOL_FILE).write_text(
            prompts.protocol_document(
                public.summary(),
                run_dir=str(run_dir),
                max_rounds=cfg.max_rounds,
                evidence=cfg.evidence,
                budget=cfg.budget,
                images=cfg.images,
                timeout=cfg.experiment_timeout,
            )
        )
        s._log_start(public)
        return s

    @classmethod
    def open(cls, run_dir: str | Path) -> Session:
        """Attach to the session in ``run_dir``."""
        return cls(run_dir)

    # ---- state -----------------------------------------------------------------------------
    def _reload(self) -> None:
        self.state = json.loads((self.run_dir / SESSION_FILE).read_text())

    def _save(self) -> None:
        self.state["updated"] = now_iso()
        _write_json(self.run_dir / SESSION_FILE, self.state)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        outer = self._lock.acquire()
        try:
            if outer:
                self._reload()
            yield
        finally:
            self._lock.release()

    @property
    def config(self) -> SessionConfig:
        return SessionConfig.from_dict(self.state["config"])

    @property
    def task(self) -> Task:
        """The public task of this session (``RUN_DIR/task``)."""
        if self._task is None:
            self._task = Task.load(self.task_dir, hidden=False)
        return self._task

    @property
    def task_dir(self) -> Path:
        return self.run_dir / self.state["task"]["dir"]

    @property
    def closed(self) -> bool:
        return bool(self.state.get("closed"))

    @property
    def rounds_used(self) -> int:
        return len(self.state["experiments"])

    @property
    def rounds_left(self) -> int:
        return max(0, self.config.max_rounds - self.rounds_used)

    @property
    def consecutive_invalid(self) -> int:
        return int(self.state.get("consecutive_invalid", 0))

    @property
    def evidence_mode(self) -> str:
        return self.config.evidence

    def _mark_command(self, name: str) -> bool:
        """Remember when the agent's first command ran (``agent_seconds`` counts from it); call
        under the lock. True when the state changed (the caller saves it)."""
        if self.state.get("first_command_ts") is not None or self.closed:
            return False
        self.state["first_command_ts"] = time.time()
        self.state["first_command"] = name
        return True

    def best_id(self) -> str | None:
        """The best model on the full evidence (:func:`~nefi.scientist.evidence.best_packet`:
        the accepted model with the lowest score, else the lowest score)."""
        best, _ = best_packet(self.packets(), "full")
        return None if best is None else best.model_id

    def best_model(self, mode: str | None = None) -> tuple[str | None, str]:
        """``(model_id, rule)`` of the best model as the agent may see it: on the full evidence,
        or, in ``misfit_only`` mode (the default for such sessions), the model whose χ_fit is
        closest to 1 — no withheld field enters."""
        best, rule = best_packet(self.packets(), mode or self.config.evidence)
        return (None if best is None else best.model_id), rule

    def model_ids(self) -> list[str]:
        return list(self.state["models"])

    def spec(self, model_id: str) -> ModelSpec:
        """The registered model ``model_id`` (re-validated from its file)."""
        mid = normalize_model_id(model_id)
        if mid not in self.state["models"]:
            raise SessionError(self._unknown(mid))
        source = (self.run_dir / self.state["models"][mid]["file"]).read_text()
        spec, errors = check_source(source, model_id=mid)
        if errors or spec is None:  # pragma: no cover - files are validated on registration
            raise SessionError(f"{mid} no longer validates: {errors}")
        return spec

    def packet(self, model_id: str) -> EvidencePacket | None:
        """The stored evidence of ``model_id`` (``None`` when it was not run)."""
        mid = normalize_model_id(model_id)
        for e in self.state["experiments"]:
            if e["model_id"] == mid:
                return EvidencePacket.load(self.run_dir / e["evidence"])
        return None

    def packets(self) -> list[EvidencePacket]:
        """Evidence of every experiment, in order."""
        return [
            EvidencePacket.load(self.run_dir / e["evidence"]) for e in self.state["experiments"]
        ]

    def _unknown(self, mid: str) -> str:
        known = ", ".join(self.model_ids()) or "none yet"
        return f"unknown model {mid!r} (proposed: {known})"

    # ---- protocol steps --------------------------------------------------------------------
    def inspect(self) -> dict[str, Any]:
        """Statistics and thumbnails of the measurement (``figures/data_*.png``)."""
        task = self.task
        summary = task.summary()
        stats = data_summary(task.data.y, task.observed_mask(), noise_std=task.data.noise_std)
        figs: dict[str, str] = {}
        try:
            y = task.data.y
            y_show = y.real if y.is_complex() else y
            paths = plot_data(self.run_dir / "figures", y_show, task.observed_mask())
            figs = {k: str(Path(p).relative_to(self.run_dir)) for k, p in paths.items()}
        except Exception as e:  # noqa: BLE001 - thumbnails are optional (matplotlib missing)
            figs = {}
            stats["figures_error"] = f"{type(e).__name__}: {e}"
        cfg = self.config
        result = {
            "task": summary["name"],
            "unknown": summary["unknown"],
            "data": summary["data"],
            "known": summary["known"],
            "holdout": summary["holdout"] if cfg.holdout else "no entries are held out",
            **stats,
            "experiments": {"max": cfg.max_rounds, "used": self.rounds_used},
            "budget": prompts.budget_description(
                cfg.budget if cfg.budget is not None else task.budget, task.shape
            ),
            "figures": figs,
        }
        with self._locked():
            first = not self.state["inspected"]
            self.state["inspected"] = True
            if self._mark_command("inspect") or first:
                self._save()
            if first:
                self._log_inspect(result)
        return result

    def propose(self, source: str, note: str | None = None) -> ProposeResult:
        """Validate ``source`` and register it as the next model ``v{k}`` (idempotent)."""
        with self._locked():
            if self.closed:
                raise SessionError("the session is closed; start a new one to propose models")
            self._mark_command("propose")  # saved by every path below
            spec, errors = check_source(source)
            if errors or spec is None:
                sha = hashlib.sha256(str(source).encode()).hexdigest()
                self.state["consecutive_invalid"] = self.consecutive_invalid + 1
                seen = any(p["sha256"] == sha for p in self.state["invalid_proposals"])
                self.state["invalid_proposals"].append(
                    {"sha256": sha, "errors": errors, "time": now_iso()}
                )
                self._save()
                self.transcript.log("propose", ok=False, sha256=sha, errors=errors)
                if not seen:
                    self._log_invalid(sha, errors, str(source), note)
                return ProposeResult(ok=False, errors=errors)
            self.state["consecutive_invalid"] = 0
            for mid, m in self.state["models"].items():
                if m["sha256"] == spec.sha256:
                    spec.model_id = mid
                    self._save()
                    return ProposeResult(ok=True, model_id=mid, spec=spec, duplicate_of=mid)
            mid = f"v{len(self.state['models']) + 1}"
            spec.model_id = mid
            rel = f"models/{mid}.py"
            (self.run_dir / rel).write_text(source)
            entry = {
                "file": rel,
                "sha256": spec.sha256,
                "hypothesis": spec.hypothesis,
                "note": (note or "").strip() or None,
                "proposed": now_iso(),
                **{k: v for k, v in spec.summary().items() if k not in ("model_id", "hypothesis")},
            }
            self.state["models"][mid] = entry
            self._save()
            self.transcript.log("propose", ok=True, model_id=mid, model=entry, source=source)
            self._log_model(mid, spec, note)
            return ProposeResult(ok=True, model_id=mid, spec=spec)

    def experiment(self, model_id: str, timeout: float | None = None) -> ExperimentResult:
        """Run ``model_id`` in the sandbox and store its evidence (idempotent: a model runs
        once).

        ``timeout`` can only lower the session's ``experiment_timeout``. An experiment that
        fails or exceeds the limit still uses one of the experiments.
        """
        mid = normalize_model_id(model_id)
        with self._locked():
            if mid not in self.state["models"]:
                raise SessionError(self._unknown(mid))
            stored = self.packet(mid)
            if stored is not None:
                if self._mark_command("experiment"):
                    self._save()
                return ExperimentResult(stored, cached=True, run_dir=self.run_dir)
            if self.closed:
                raise SessionError("the session is closed; no further experiments can run")
            cfg = self.config
            if self.rounds_used >= cfg.max_rounds:
                raise SessionError(
                    f"no experiments left ({self.rounds_used} of {cfg.max_rounds} used); "
                    "call finish with the best model"
                )
            self._mark_command("experiment")
            limit = float(cfg.experiment_timeout)
            if timeout is not None and float(timeout) > 0:
                limit = min(limit, float(timeout))
            mode = cfg.evidence
            source = (self.run_dir / self.state["models"][mid]["file"]).read_text()
            workdir = self.run_dir / "experiments" / mid
            self.transcript.log("experiment_start", model_id=mid)
            res = sandbox_run(
                source,
                self.task_dir,
                workdir,
                timeout=limit,
                model_id=mid,
                seed=cfg.seed,
                device=cfg.device,
                holdout=cfg.holdout,
                budget=cfg.budget,
                figures=True,
                limits=SandboxLimits(memory_mb=cfg.memory_mb),
            )
            packet = res.packet
            packet.figures = self._place_figures(mid, packet.figures, mode)
            if packet.recon:
                packet.recon = str(Path(packet.recon).resolve().relative_to(self.run_dir))
            rel = f"evidence/{mid}.json"
            packet.save(self.run_dir / rel)
            entry: dict[str, Any] = {"model_id": mid, "evidence": rel, "ok": packet.ok}
            if mode == "full":
                entry.update(score=_num(packet.score), accepted=packet.accepted)
            else:  # session.json is in the run directory: only agent-visible fields
                entry["chi_fit"] = _num(packet.chi_fit) if packet.ok else None
            entry.update(n_params=packet.n_params, seconds=round(res.seconds, 3), time=now_iso())
            self.state["experiments"].append(entry)
            self.state["best"] = self.best_id() if mode == "full" else None
            self._save()
            record: dict[str, Any] = (
                {"packet": packet.to_dict()}
                if mode == "full"
                else {"evidence": rel, "view": packet.agent_view(mode)}
            )
            self.transcript.log(
                "experiment",
                model_id=mid,
                seconds=round(res.seconds, 3),
                returncode=res.returncode,
                timed_out=res.timed_out,
                **record,
            )
            self._log_evidence(packet)
            return ExperimentResult(packet, cached=False, run_dir=self.run_dir)

    def _place_figures(self, mid: str, figures: Mapping[str, str], mode: str) -> dict[str, str]:
        """Copy an experiment's figures into the run directory: the ones an agent may see in
        ``mode`` to ``figures/<id>_<name>.png``, the others (the full-evidence figures of a
        ``misfit_only`` session) to ``evidence/figures_full/``. Returns run-relative paths."""
        visible = AGENT_FIGURES.get(mode, AGENT_FIGURES["misfit_only"])
        out: dict[str, str] = {}
        for name, path in figures.items():
            src = Path(path)
            if not src.is_file():
                continue
            folder = self.run_dir / ("figures" if name in visible else FULL_FIGURES_DIR)
            folder.mkdir(parents=True, exist_ok=True)
            dst = folder / f"{mid}_{src.name}"
            shutil.copyfile(src, dst)
            out[name] = str(dst.relative_to(self.run_dir))
        return out

    def compare(self, model_ids: Sequence[str] | None = None) -> dict[str, Any]:
        """All experiments as rows (best first), the best model, the rule that chose it and its
        parameters. With ``misfit_only`` evidence the rows and the ranking use only the fit on
        the fitted entries."""
        mode = self.config.evidence
        with self._locked():
            if self._mark_command("compare"):
                self._save()
        wanted = None if not model_ids else {normalize_model_id(m) for m in model_ids}
        packets = [p for p in self.packets() if wanted is None or p.model_id in wanted]
        ranked = rank_packets(packets, mode)
        best, rule = best_packet(packets, mode)
        rows = [p.summary_row(mode) for p in ranked]
        for r in rows:
            m = self.state["models"].get(r["model_id"], {})
            r["hypothesis"] = (m.get("note") or m.get("hypothesis") or "").split("\n")[0][:120]
        return {
            "models": rows,
            "best": None if best is None else best.model_id,
            "best_rule": rule,
            "best_params": {} if best is None else {k: _num(v) for k, v in best.params.items()},
            "ranking": RANKINGS.get(mode, RANKINGS["misfit_only"]),
            "experiments_used": self.rounds_used,
            "experiments_left": self.rounds_left,
        }

    def finish(
        self,
        model_id: str,
        summary: str,
        physics: str,
        *,
        stop_reason: str = "finished",
        usage: Usage | None = None,
        agent_model: str | None = None,
    ) -> Outcome:
        """End the investigation with ``model_id`` and write ``outcome.json`` (idempotent).

        ``agent_model`` names the agent that drove the session (stored in ``outcome.json``).
        """
        mid = normalize_model_id(model_id)
        with self._locked():
            fin = {"model_id": mid, "summary": str(summary), "discovered_physics": str(physics)}
            if self.closed:
                prev = self.state.get("finish")
                if prev and all(prev.get(k) == v for k, v in fin.items()):
                    return self.outcome()
                raise SessionError(
                    "the session is already closed"
                    + (f" (finished with {prev['model_id']})" if prev else "")
                )
            if mid not in self.state["models"]:
                raise SessionError(self._unknown(mid))
            if self.packet(mid) is None:
                run = [e["model_id"] for e in self.state["experiments"]]
                raise SessionError(
                    f"{mid} has no experiment; run it first or finish with one of: "
                    f"{', '.join(run) or 'none (run an experiment first)'}"
                )
            self.state["finish"] = {**fin, "time": now_iso()}
            if agent_model:
                self.state["agent_model"] = str(agent_model)
            self._mark_command("finish")
            self._save()
            self.transcript.log("finish", **fin)
            return self.close(stop_reason, usage=usage)

    def close(self, stop_reason: str, *, usage: Usage | None = None) -> Outcome:
        """Close the session (with or without a finish) and write ``outcome.json``."""
        with self._locked():
            if self.closed:
                return self.outcome()
            self.state["closed"] = True
            self.state["stop_reason"] = str(stop_reason)
            self.state["finished"] = now_iso()
            self.state["finished_ts"] = time.time()
            if usage is not None:
                self.state["usage"] = usage.to_dict()
            self._save()
            outcome = self.outcome()
            outcome.save(self.run_dir / OUTCOME_FILE)
            self.transcript.log("close", stop_reason=str(stop_reason), outcome=outcome.summary())
            self._log_outcome(outcome)
            return outcome

    # ---- derived ---------------------------------------------------------------------------
    def converged(self, improvement: float = IMPROVEMENT_STOP) -> bool:
        """True when the best model is accepted and the last experiment improved the best score
        by no more than ``improvement`` (relative). Uses the full evidence (the loop asks only
        in full-evidence sessions)."""
        packets = self.packets()
        scores = [p.score if p.ok and math.isfinite(p.score) else math.inf for p in packets]
        if len(scores) < 2:
            return False
        prev, new = min(scores[:-1]), min(scores)
        if not math.isfinite(prev):
            return False
        best, _ = best_packet(packets, "full")
        return best is not None and best.accepted and (prev - new) <= improvement * abs(prev)

    def status_line(self) -> str:
        """``[status] experiments used: …; best so far: …`` with the rule that chose the best
        model — on the full evidence the accepted model with the lowest score (else the lowest
        score), with ``misfit_only`` evidence the model whose χ_fit is closest to 1."""
        cfg = self.config
        best, rule = best_packet(self.packets(), cfg.evidence)
        if best is None:
            return prompts.status_line(self.rounds_used, cfg.max_rounds, None, None, None)
        if cfg.evidence == "misfit_only":
            return prompts.status_line(
                self.rounds_used,
                cfg.max_rounds,
                best.model_id,
                None,
                None,
                chi_fit=best.chi_fit,
                rule=rule,
            )
        return prompts.status_line(
            self.rounds_used, cfg.max_rounds, best.model_id, best.score, best.accepted, rule=rule
        )

    def record_usage(self, usage: Usage) -> None:
        """Store the language-model usage so far (API driver)."""
        with self._locked():
            self.state["usage"] = usage.to_dict()
            self._save()

    def outcome(self) -> Outcome:
        """The outcome as of now (``outcome.json`` is written by :meth:`close`)."""
        packets = self.packets()
        best_p, _ = best_packet(packets, "full")
        best = None if best_p is None else best_p.model_id
        best_source = None
        if best is not None:
            best_source = (self.run_dir / self.state["models"][best]["file"]).read_text()
        end = self.state.get("finished_ts") or time.time()
        compute = sum((p.run.seconds + p.run.setup_seconds) for p in packets if p.run is not None)
        active = sum(float(e.get("seconds") or 0.0) for e in self.state["experiments"])
        first = self.state.get("first_command_ts")
        config = dict(self.state["config"])
        config.update(self.state.get("meta", {}).get("scientist", {}))
        return Outcome(
            task=self.state["task"]["name"],
            run_dir=self.run_dir,
            driver=self.state.get("driver", "external"),
            backend=self.state.get("backend"),
            stop_reason=self.state.get("stop_reason") or "open",
            best_model_id=best,
            best_source=best_source,
            best_evidence=best_p,
            accepted=bool(best_p is not None and best_p.accepted),
            finish=self.state.get("finish"),
            packets=packets,
            models=dict(self.state["models"]),
            rounds=self.rounds_used,
            max_rounds=self.config.max_rounds,
            usage=Usage.from_dict(self.state.get("usage")),
            seconds=float(end - self.state["created_ts"]),
            compute_seconds=float(compute),
            config=config,
            created=self.state["created"],
            finished=self.state.get("finished"),
            notebook_path=self.run_dir / NOTEBOOK_FILE,
            transcript_path=self.run_dir / TRANSCRIPT_FILE,
            agent_model=self.state.get("agent_model"),
            active_seconds=float(active),
            agent_seconds=None if first is None else max(0.0, float(end) - float(first)),
        )

    # ---- notebook --------------------------------------------------------------------------
    def note_agent(self, text: str, thinking: str = "") -> None:
        """Record the agent's words (and reasoning summary) in the notebook."""
        if text and text.strip():
            self.notebook.quote(text, "agent")
        if thinking and thinking.strip():
            body = "\n".join("> " + ln if ln else ">" for ln in thinking.strip().splitlines())
            self.notebook.write(
                f"<details><summary>reasoning summary</summary>\n\n{body}\n\n</details>"
            )

    def _log_start(self, task: Task) -> None:
        cfg = self.config
        st = self.state
        s = task.summary()
        nb = self.notebook
        nb.heading(f"Lab notebook: {task.name}", 1)
        driver = st["driver"] + (f" ({st['backend']})" if st.get("backend") else "")
        budget = cfg.budget if cfg.budget is not None else task.budget
        nb.bullets(
            {
                "started": st["created"],
                "driver": driver,
                "experiments": cfg.max_rounds,
                "wall-clock limit per experiment": f"{cfg.experiment_timeout:g} s",
                "evidence": cfg.evidence,
                "figures to the agent": cfg.images,
                "hold-out": s["holdout"] if cfg.holdout else "off",
                "nefi budget per experiment": prompts.budget_description(budget, task.shape),
                "seed": cfg.seed,
                "device": cfg.device,
            }
        )
        nb.heading("Brief")
        nb.quote(task.brief)
        items: dict[str, Any] = {
            "unknown": f"`{task.field_name}` on {tuple(task.shape)}",
            "measurement": f"{tuple(s['data']['shape'])}, {s['data']['dtype']}, "
            f"{100 * s['data']['observed_fraction']:.0f} % observed",
            "noise σ": s["data"]["noise_std"] if s["data"]["noise_std"] else "unknown",
        }
        if s["data"].get("noise_model") is not None:
            items["noise model (stated)"] = noise_label(s["data"]["noise_model"])
        items["known constants"] = s["known"] or "none"
        nb.bullets(items)
        self.transcript.log(
            "session_init",
            task=task.name,
            digest=st["task"]["digest"],
            driver=st["driver"],
            backend=st.get("backend"),
            config=st["config"],
        )

    def _log_inspect(self, r: dict[str, Any]) -> None:
        nb = self.notebook
        nb.heading("Data")
        v, n = r.get("values", {}), r.get("noise", {})
        rows = [
            {"quantity": "range", "value": f"{_fmt(v.get('min'))} … {_fmt(v.get('max'))}"},
            {"quantity": "mean ± std", "value": f"{_fmt(v.get('mean'))} ± {_fmt(v.get('std'))}"},
            {"quantity": "noise σ", "value": n.get("known_sigma") or n.get("estimated_sigma")},
            {"quantity": "σ estimator", "value": n.get("estimator")},
            {"quantity": "SNR (std / σ)", "value": n.get("snr")},
            {"quantity": "integer valued", "value": v.get("integer_valued")},
        ]
        nb.table(rows)
        fr = r.get("frames")
        if fr and fr.get("mean"):
            nb.paragraph(f"Slices along axis {fr.get('axis', 0)} ({fr.get('n')}):")
            nb.table(
                [
                    {"slice": k, **{q: fr[q][k] for q in ("mean", "std", "min", "max")}}
                    for k in range(len(fr["mean"]))
                ]
            )
        for name, rel in r.get("figures", {}).items():
            nb.image(rel, name)
        self.transcript.log("inspect", result=r)

    def _log_model(self, mid: str, spec: ModelSpec, note: str | None) -> None:
        nb = self.notebook
        nb.heading(f"Hypothesis {mid}")
        if note and note.strip():
            nb.quote(note, "note")
        nb.paragraph(spec.hypothesis or "(no docstring)")
        nb.bullets(
            {
                "prior": f"`{spec.prior}`",
                "noise": noise_label(spec.noise),
                "representation": spec.representation,
                "budget": spec.budget if spec.budget is not None else "task budget",
            }
        )
        if spec.params:
            nb.table([{"parameter": k, **p.to_dict()} for k, p in spec.params.items()])
        nb.code(spec.source, summary=f"model file {mid}.py")
        if spec.warnings:
            nb.bullets([f"warning: {w}" for w in spec.warnings])

    def _log_invalid(self, sha: str, errors: list[str], source: str, note: str | None) -> None:
        nb = self.notebook
        nb.heading(f"Rejected proposal ({sha[:8]})", 3)
        if note and note.strip():
            nb.quote(note, "note")
        nb.bullets(errors)
        nb.code(source, summary="rejected model file")

    def _log_evidence(self, p: EvidencePacket) -> None:
        """The evidence of one experiment, as the agent sees it in this session's mode."""
        nb = self.notebook
        mode = self.config.evidence
        if not p.ok:
            nb.heading(f"Evidence {p.model_id}: failed", 3)
            nb.code(p.error or p.verdict, lang="text")
            return
        v = p.agent_view(mode)
        nb.heading(f"Evidence {p.model_id}", 3)
        nb.paragraph(f"**{v['verdict']}**")
        run = p.run
        row: dict[str, Any] = {"χ_fit": v.get("chi_fit")}
        if mode == "full":
            row.update(
                {
                    "χ_holdout": v.get("chi_holdout"),
                    "structure": (v.get("residual") or {}).get("structure_score"),
                    "score": v.get("score"),
                    "accepted": v.get("accepted"),
                }
            )
        row.update(
            {
                "n_params": p.n_params,
                "steps": None if run is None else run.steps,
                "seconds": None if run is None else round(run.seconds + run.setup_seconds, 2),
            }
        )
        nb.table([row])
        bounds = v.get("params_at_bound") or {}
        if v.get("params"):
            nb.bullets(
                {
                    k: f"{val:.4g}" + (f" (at the {bounds[k]} bound)" if k in bounds else "")
                    for k, val in v["params"].items()
                }
            )
        for name in SHOWN_FIGURES.get(mode, SHOWN_FIGURES["misfit_only"]):
            if name in p.figures:
                nb.image(p.figures[name], f"{p.model_id} {name}")

    def _log_outcome(self, o: Outcome) -> None:
        """The outcome, restricted to what the agent saw in this session's evidence mode."""
        nb = self.notebook
        mode = self.config.evidence
        nb.heading("Outcome")
        s = o.summary(mode)
        best = s.get("best_model_id")
        if best is None:
            best_text = "none"
        elif mode == "full":
            b = o.best_evidence
            state = "accepted" if o.accepted else "not accepted"
            best_text = f"{best} (score {b.score:.3g}, {state}; {s['best_rule']})"
        else:
            best_text = f"{best} ({s['best_rule']})"
        agent = "–" if o.agent_seconds is None else f"{o.agent_seconds:.1f} s"
        items: dict[str, Any] = {
            "stop reason": o.stop_reason,
            "best model": best_text,
            "experiments": f"{o.rounds} of {o.max_rounds}",
            "time": f"{agent} from the first command (experiments {o.active_seconds:.1f} s, "
            f"inversions {o.compute_seconds:.1f} s; {o.seconds:.1f} s since the session started)",
        }
        if o.usage.requests:
            items["language model"] = (
                f"{o.usage.requests} requests, {o.usage.total_tokens} tokens, "
                f"≈ ${o.usage.cost_usd:.2f}"
            )
        nb.bullets(items)
        if o.finish:
            nb.paragraph(f"**Chosen model:** {o.finish['model_id']}")
            nb.quote(o.finish.get("summary", ""), "summary")
            nb.quote(o.finish.get("discovered_physics", ""), "discovered physics")
        rows = [p.summary_row(mode) for p in o.packets]
        columns = ["model_id", "ok", "chi_fit"]
        if mode == "full":
            columns += ["chi_holdout", "structure", "score", "accepted"]
        if rows:
            nb.table(rows, [*columns, "n_params"])


def compare_markdown(result: Mapping[str, Any]) -> str:
    """Markdown table of a :meth:`Session.compare` result."""
    rows = [dict(r) for r in result.get("models", [])]
    for r in rows:
        if r.get("model_id") == result.get("best"):
            r["model_id"] = f"**{r['model_id']}**"
    return markdown_table(rows)


def default_run_dir(root: str | Path, task_name: str) -> Path:
    """``root/<task>/<YYYYmmdd-HHMMSS>`` (with a suffix when it exists)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = Path(root) / task_name / stamp
    p, k = base, 1
    while p.exists():
        k += 1
        p = base.with_name(f"{stamp}-{k}")
    return p


__all__ = [
    "PUBLIC_FILES",
    "SESSION_FILE",
    "ExperimentResult",
    "Outcome",
    "ProposeResult",
    "Session",
    "SessionConfig",
    "SessionError",
    "compare_markdown",
    "default_run_dir",
    "normalize_model_id",
    "task_digest",
]
