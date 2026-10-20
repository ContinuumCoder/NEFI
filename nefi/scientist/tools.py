"""The tools of the protocol, as tool definitions and handlers over a :class:`Session`.

``inspect_data``, ``propose_model``, ``run_experiment``, ``screen_residual``, ``polish_model``,
``compare_models`` and ``finish`` map one-to-one onto :meth:`Session.inspect`,
:meth:`~Session.propose`, :meth:`~Session.experiments`, :meth:`~Session.screen`,
:meth:`~Session.polish`, :meth:`~Session.compare` and :meth:`~Session.finish`, so an API-driven
agent and an external agent using the ``nefi scientist-session-*`` commands see the same
evidence and leave the same run directory. Results are JSON text, followed by the figures as
image blocks when images are enabled; with ``evidence="misfit_only"`` the hold-out, residual
structure, score and acceptance are withheld from the agent (they are still computed and stored
for the benchmark), every "best model" a result names is the one whose χ_fit is closest to 1,
and ``screen_residual`` (which reads the residual structure and the hold-out) is not offered.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..errors import NefiError
from .llm import ToolCall, Usage, image_block
from .session import MAX_PARALLEL, POLISH_BUDGET, POLISH_RESTARTS, ExperimentResult, Session

log = logging.getLogger("nefi.scientist")

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "inspect_data",
        "description": (
            "Statistics of the measurement: shape, value range and percentiles, the noise level "
            "(known, or estimated from the data) and how it varies with the signal level, "
            "spatial correlation and the spectrum, plus thumbnails. Call this once, at the start."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "propose_model",
        "description": (
            "Submit a complete forward-model file (Python source following the model-file "
            "contract of the system prompt). It is checked statically, then its forward runs "
            "once in the sandbox (a dry run on the CPU: PARAMS at their init values, the field "
            "constant at the start value of PRIOR; no experiment is used). On success it is "
            "registered under a new id (v1, v2, …) that run_experiment takes. On failure the "
            "problems are listed (line numbers, or the dry run's traceback, wrong shape or "
            "non-finite output): fix them and submit again. Submitting an identical file "
            "returns its existing id."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "The full model file: docstring, PARAMS, PRIOR, NOISE, "
                    "REPRESENTATION, BUDGET, WARM_START (optional) and forward(x, p).",
                }
            },
            "required": ["source"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_experiment",
        "description": (
            "Invert the measurement with a registered model (held-out entries are excluded "
            "from the fit) and return its evidence packet: χ on fitted and held-out entries, "
            "residual structure, parameter estimates, the score and whether the model is "
            "accepted, plus figures when enabled. Uses one experiment of the budget; results "
            "are deterministic, so a model is run only once. Give model_ids (up to "
            f"{MAX_PARALLEL}) to run several models in one call: they run concurrently when the "
            "GPU has room, and each counts as one experiment."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "Id from propose_model, e.g. v2."},
                "model_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_PARALLEL,
                    "description": 'Several ids to run in one call, e.g. ["v4", "v5"].',
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "screen_residual",
        "description": (
            "Free (uses no experiment): fit candidate corrections to the stored residual of a "
            "model that was run, by linear least squares with the field held fixed — per-slice "
            "gains and offsets, response polynomials, Gaussian blurs, a scatter halo, smooth "
            "drifts and surfaces, sub-pixel shifts, lag, support, a Beer–Lambert map — and "
            "report the share of the misfit each removes on the fitted and on the held-out "
            "entries (the honest number), with the fitted coefficients in natural units. Use it "
            "to rank mechanisms before writing the next revision; a screen is evidence, not a "
            "model."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "A model that was run, e.g. v2."},
                "candidates": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": 'Candidate names or prefixes (e.g. ["blur", "slices"]); '
                    "default: every family that applies to the data.",
                },
            },
            "required": ["model_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "polish_model",
        "description": (
            "Rerun a model that was run with a longer budget from several seeds (the first "
            "keeps its WARM_START, the restarts start cold). Counts as one experiment. Returns "
            "the best run's evidence, which from then on is the model's evidence (compare_models "
            "and finish use it), and the mean and spread of every nuisance estimate over the "
            "runs: their uncertainty. Use it on the chosen model after the last revision."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "The model to polish, e.g. v3."},
                "budget": {
                    "type": "string",
                    "description": f"nefi budget of each run (default {POLISH_BUDGET!r}): "
                    "quick, default, thorough or a number of steps.",
                },
                "restarts": {
                    "type": "integer",
                    "description": f"Runs from further seeds (default {POLISH_RESTARTS}).",
                },
            },
            "required": ["model_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_models",
        "description": (
            "Table of all experiments run so far, best first, with the best model and its "
            "parameter estimates. Optionally restricted to some model ids."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Model ids to compare (default: all).",
                }
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "finish",
        "description": (
            "End the investigation with the chosen model (one that was run). Call it when the "
            "best model is accepted and further revisions are unlikely to help, or when the "
            "experiments are spent."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "The chosen model, e.g. v3."},
                "summary": {
                    "type": "string",
                    "description": "What was tested and what the evidence showed (a few "
                    "sentences).",
                },
                "discovered_physics": {
                    "type": "string",
                    "description": "The mechanisms of the chosen model in physical terms, "
                    "with parameter estimates and units.",
                },
            },
            "required": ["model_id", "summary", "discovered_physics"],
            "additionalProperties": False,
        },
    },
]

#: tools withheld in each evidence mode (screening reads the residual structure and hold-out)
WITHHELD_TOOLS: dict[str, tuple[str, ...]] = {"full": (), "misfit_only": ("screen_residual",)}


@dataclass
class ToolResult:
    """The result of one tool call.

    Attributes:
        content: ``tool_result`` content for the conversation (text and image blocks).
        is_error: the call failed or was refused.
        data: structured result (logged in the transcript).
        images: paths of the figures included as image blocks.
        experiment: a new experiment ran during this call.
        finished: ``finish`` succeeded.
    """

    content: list[dict[str, Any]]
    is_error: bool = False
    data: dict[str, Any] = field(default_factory=dict)
    images: list[str] = field(default_factory=list)
    experiment: bool = False
    finished: bool = False

    def block(self, tool_use_id: str) -> dict[str, Any]:
        """The ``tool_result`` content block."""
        b: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_use_id}
        b["content"] = self.content
        if self.is_error:
            b["is_error"] = True
        return b


def _text(obj: Any) -> dict[str, Any]:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    return {"type": "text", "text": text}


def error_result(message: str, **data: Any) -> ToolResult:
    return ToolResult([_text({"error": message, **data})], is_error=True, data={"error": message})


def _ids(args: dict[str, Any]) -> list[str] | None:
    """The model ids of a ``run_experiment`` call (``model_ids`` or ``model_id``, a string or a
    list); ``None`` when there are none."""
    raw: Any = args.get("model_ids")
    if raw in (None, "", []):
        raw = args.get("model_id")
    if isinstance(raw, str | int):
        raw = [p for p in str(raw).replace(",", " ").split() if p]
    if not isinstance(raw, list) or not raw or not all(isinstance(m, str | int) for m in raw):
        return None
    return [str(m) for m in raw]


class ToolBox:
    """Tool definitions and handlers bound to a session.

    Args:
        session: the investigation.
        images: attach figures as image blocks.
        evidence: ``"full"`` or ``"misfit_only"``.
    """

    def __init__(self, session: Session, *, images: bool = True, evidence: str = "full") -> None:
        self.session = session
        self.images = bool(images)
        self.evidence = evidence

    @property
    def names(self) -> list[str]:
        """The tools offered in this evidence mode."""
        withheld = WITHHELD_TOOLS.get(self.evidence, WITHHELD_TOOLS["misfit_only"])
        return [t["name"] for t in TOOL_SCHEMAS if t["name"] not in withheld]

    def schemas(self) -> list[dict[str, Any]]:
        """The tool definitions (identical for the whole session)."""
        names = set(self.names)
        return [dict(t) for t in TOOL_SCHEMAS if t["name"] in names]

    def _images(self, paths: list[str]) -> list[dict[str, Any]]:
        out = []
        for p in paths:
            try:
                out.append(image_block(p))
            except OSError as e:  # pragma: no cover - figure missing on disk
                log.warning("figure %s unavailable: %s", p, e)
        return out

    def handle(
        self,
        call: ToolCall,
        *,
        finish_only: bool = False,
        allow: tuple[str, ...] = (),
        stop_reason: str = "finished",
        usage: Usage | None = None,
    ) -> ToolResult:
        """Execute ``call``; refusals and failures become error results, never exceptions.

        ``finish_only`` accepts only ``finish`` (and the tools named in ``allow``).
        """
        name, args = call.name, dict(call.input or {})
        if finish_only and name != "finish" and name not in allow:
            return error_result("the investigation is over: call finish with the model you choose")
        if name not in self.names:
            return error_result(f"unknown tool {name!r}; tools: {self.names}")
        try:
            if name == "inspect_data":
                return self.inspect_data()
            if name == "propose_model":
                source = args.get("source")
                if not isinstance(source, str) or not source.strip():
                    return error_result("propose_model needs 'source': the complete model file")
                return self.propose_model(source)
            if name == "run_experiment":
                ids = _ids(args)
                if ids is None:
                    return error_result(
                        "run_experiment needs 'model_id' (e.g. 'v1') or 'model_ids' (a list)"
                    )
                return self.run_experiment(ids)
            if name == "screen_residual":
                mid = args.get("model_id")
                if not isinstance(mid, str | int):
                    return error_result("screen_residual needs 'model_id', e.g. 'v1'")
                cands = args.get("candidates")
                if isinstance(cands, str):
                    cands = [c for c in cands.replace(",", " ").split() if c]
                if cands is not None and not isinstance(cands, list):
                    return error_result("'candidates' must be a list of names")
                return self.screen_residual(str(mid), cands)
            if name == "polish_model":
                mid = args.get("model_id")
                if not isinstance(mid, str | int):
                    return error_result("polish_model needs 'model_id', e.g. 'v3'")
                return self.polish_model(str(mid), args.get("budget"), args.get("restarts"))
            if name == "compare_models":
                ids = args.get("model_ids")
                if ids is not None and not isinstance(ids, list):
                    return error_result("'model_ids' must be a list of ids")
                return self.compare_models(ids)
            if name == "finish":
                missing = [
                    k for k in ("model_id", "summary", "discovered_physics") if not args.get(k)
                ]
                if missing:
                    return error_result(f"finish needs {', '.join(missing)}")
                return self.finish(
                    str(args["model_id"]),
                    str(args["summary"]),
                    str(args["discovered_physics"]),
                    stop_reason=stop_reason,
                    usage=usage,
                )
            return error_result(f"unknown tool {name!r}; tools: {self.names}")  # pragma: no cover
        except NefiError as e:
            return error_result(e.args[0] if e.args else str(e))
        except Exception as e:  # noqa: BLE001 - a broken handler must not end the investigation
            log.exception("tool %s failed", name)
            return error_result(f"{type(e).__name__}: {e}")

    # ---- handlers --------------------------------------------------------------------------
    def inspect_data(self) -> ToolResult:
        r = self.session.inspect()
        paths = [str(self.session.run_dir / p) for p in r.get("figures", {}).values()]
        content = [_text(r)]
        if self.images:
            content += self._images(paths)
        return ToolResult(content, data=r, images=paths if self.images else [])

    def propose_model(self, source: str) -> ToolResult:
        res = self.session.propose(source)
        d = res.to_dict()
        return ToolResult([_text(d)], is_error=not res.ok, data=d)

    def run_experiment(self, model_ids: list[str] | str) -> ToolResult:
        ids = [model_ids] if isinstance(model_ids, str) else list(model_ids)
        if len(ids) == 1:
            results = [self.session.experiment(ids[0])]
        else:
            results = self.session.experiments(ids, parallel=True)
        views = [r.view(self.evidence) for r in results]
        paths = [str(p) for r in results for p in r.figure_paths(self.evidence).values()]
        if len(results) == 1:
            body: dict[str, Any] = views[0]
            data: dict[str, Any] = {
                "model_id": results[0].packet.model_id,
                "cached": results[0].cached,
                "view": views[0],
            }
        else:
            batch = next((r.batch for r in results if r.batch), None)
            body = {"experiments": views}
            if batch:
                body["batch"] = {k: batch[k] for k in ("models", "slots", "reason", "seconds")}
            data = {
                "model_ids": [r.packet.model_id for r in results],
                "cached": [r.cached for r in results],
                "views": views,
                "batch": batch,
            }
        content = [_text(body)]
        if self.images:
            content += self._images(paths)
        return ToolResult(
            content,
            is_error=not all(r.packet.ok for r in results),
            data=data,
            images=paths if self.images else [],
            experiment=any(not r.cached for r in results),
        )

    def screen_residual(self, model_id: str, candidates: list[str] | None = None) -> ToolResult:
        r = self.session.screen(model_id, candidates)
        return ToolResult([_text(r)], data={"model_id": model_id, "best": r.get("best"),
                                            "verdict": r.get("verdict")})  # fmt: skip

    def polish_model(self, model_id: str, budget: Any = None, restarts: Any = None) -> ToolResult:
        b: str | int = POLISH_BUDGET if budget in (None, "") else budget
        if isinstance(b, str) and b.strip().isdigit():
            b = int(b.strip())
        n = POLISH_RESTARTS if restarts in (None, "") else int(restarts)
        res = self.session.polish(model_id, budget=b, restarts=n)
        view = res.view(self.evidence)
        shown = ExperimentResult(res.packet, False, self.session.run_dir)
        paths = [str(p) for p in shown.figure_paths(self.evidence).values()]
        content = [_text(view)]
        if self.images:
            content += self._images(paths)
        return ToolResult(
            content,
            is_error=not res.packet.ok,
            data={"model_id": res.packet.model_id, "cached": res.cached, "view": view},
            images=paths if self.images else [],
            experiment=not res.cached,
        )

    def compare_models(self, model_ids: list[str] | None = None) -> ToolResult:
        r = self.session.compare(model_ids)
        return ToolResult([_text(r)], data=r)

    def finish(
        self,
        model_id: str,
        summary: str,
        physics: str,
        *,
        stop_reason: str = "finished",
        usage: Usage | None = None,
    ) -> ToolResult:
        o = self.session.finish(model_id, summary, physics, stop_reason=stop_reason, usage=usage)
        s = o.summary(self.evidence)  # misfit_only: the best model by the agent-visible rule
        d = {
            "ok": True,
            "finished": s["chosen_model_id"],
            "best_model_id": s["best_model_id"],
            "best_rule": s["best_rule"],
        }
        return ToolResult([_text(d)], data=d, finished=True)


__all__ = ["TOOL_SCHEMAS", "WITHHELD_TOOLS", "ToolBox", "ToolResult", "error_result"]
