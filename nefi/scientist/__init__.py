"""nefi.scientist: an agent writes the forward model, nefi inverts it, the evidence decides.

Given raw data and a short, possibly incomplete description of an instrument, a language model
proposes the forward model as PyTorch code, nefi inverts it, an evidence packet (fit against the
noise floor, held-out prediction, residual structure, parameter estimates, figures) shows where
the physics is missing, and the model revises the code. The accepted forward model is what was
discovered about the instrument; the reconstruction is the one-shot inversion.

* :class:`Scientist` / :class:`ScientistConfig` / :func:`run_task` — the loop with a language
  model behind :class:`~nefi.scientist.llm.LLMBackend` (Anthropic, mock, replay);
* :class:`Session` — the same protocol as persisted steps, for external coding agents
  (``nefi scientist-session-*``);
* :class:`Task`, :class:`TaskData`, :class:`HoldoutSpec`, :class:`HiddenTruth` — what is
  investigated;
* :func:`validate` / :class:`ModelSpec` — the model-file contract; :class:`EvidencePacket` —
  what an experiment says; :class:`Outcome` — the result.

See ``docs/scientist.md`` for the guide and ``docs/scientist/design.md`` for the contract.
"""

from __future__ import annotations

from .evidence import EvidencePacket
from .llm import AnthropicBackend, LLMBackend, MockBackend, ReplayBackend, Usage
from .loop import Scientist, ScientistConfig, run_task
from .model_spec import ModelSpec, ModelValidationError, validate
from .session import Outcome, Session, SessionConfig, SessionError
from .task import HiddenTruth, HoldoutSpec, Task, TaskData

__all__ = [
    "AnthropicBackend",
    "EvidencePacket",
    "HiddenTruth",
    "HoldoutSpec",
    "LLMBackend",
    "MockBackend",
    "ModelSpec",
    "ModelValidationError",
    "Outcome",
    "ReplayBackend",
    "Scientist",
    "ScientistConfig",
    "Session",
    "SessionConfig",
    "SessionError",
    "Task",
    "TaskData",
    "Usage",
    "run_task",
    "validate",
]
