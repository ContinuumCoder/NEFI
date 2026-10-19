"""Language-model backends: one small protocol, three implementations.

:class:`LLMBackend` is all the loop needs: ``complete(system=..., messages=..., tools=...,
max_tokens=...) -> Completion``. Messages, tool definitions and content blocks use the Anthropic
Messages format (``{"role": "user", "content": [...]}``, ``tool_use`` / ``tool_result`` blocks,
base64 ``image`` blocks); a backend for another provider translates at its boundary.

* :class:`AnthropicBackend` — the Messages API with tool use, image blocks, prompt caching (a
  breakpoint on the static system prompt plus automatic caching of the growing conversation),
  adaptive thinking with summarized reasoning, an explicit effort level, server-side refusal
  fallbacks, retries with exponential backoff on 429 / 5xx / overloaded / connection errors, and
  usage accounting with a cost estimate. The API key is read from ``ANTHROPIC_API_KEY`` only and
  never written anywhere.
* :class:`MockBackend` — replays a script of tool calls (tests, CI, demos without a key); the
  built-in script proposes the literal model of a camera, then a revised one with a blur.
* :class:`ReplayBackend` — replays the responses recorded in a run's ``transcript.jsonl``.

Assistant turns are appended to the conversation exactly as returned (thinking blocks
included), so the history the API sees is append-only.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import random
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..errors import NefiError

log = logging.getLogger("nefi.scientist")

DEFAULT_MODEL = "claude-opus-5-5"
#: largest image width (px) sent to a model
MAX_IMAGE_WIDTH = 768
#: list prices in USD per million tokens: (input, output, cache write, cache read), keyed by
#: model-id prefix. Empty by default, so the cost estimate is 0 until prices are supplied, either
#: with ``PRICES_PER_MTOK.update({"claude-opus-5-5": (in, out, write, read)})`` or through the
#: environment variable ``NEFI_LLM_PRICES`` holding the same mapping as JSON. Check current
#: pricing before budgeting a campaign.
PRICES_PER_MTOK: dict[str, tuple[float, float, float, float]] = {}
if os.environ.get("NEFI_LLM_PRICES"):
    try:
        _prices = json.loads(os.environ["NEFI_LLM_PRICES"])
        PRICES_PER_MTOK.update({str(k): tuple(float(x) for x in v) for k, v in _prices.items()})
    except (ValueError, TypeError) as exc:  # pragma: no cover - configuration error
        log.warning("NEFI_LLM_PRICES ignored: %s", exc)
#: HTTP statuses retried with backoff
RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLMError(NefiError, RuntimeError):
    """A backend could not produce a completion (missing key, exhausted script, API error)."""


# =============================================================================================
# data types
# =============================================================================================
@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass
class Usage:
    """Token usage and estimated cost, accumulated over requests."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    requests: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        """All tokens processed (uncached input, cache reads and writes, output)."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )

    def add(self, other: Usage) -> Usage:
        """Add ``other`` in place; returns ``self``."""
        for k in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
            "requests",
        ):
            setattr(self, k, getattr(self, k) + int(getattr(other, k)))
        self.cost_usd += float(other.cost_usd)
        return self

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any] | None) -> Usage:
        d = dict(d or {})
        keys = (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
            "requests",
        )
        return Usage(
            **{k: int(d.get(k, 0) or 0) for k in keys}, cost_usd=float(d.get("cost_usd", 0.0))
        )


def estimate_cost(model: str, usage: Usage) -> float:
    """USD estimate from :data:`PRICES_PER_MTOK` (0 for unknown models)."""
    key = next(
        (k for k in sorted(PRICES_PER_MTOK, key=len, reverse=True) if model.startswith(k)), None
    )
    if key is None:
        return 0.0
    p_in, p_out, p_write, p_read = PRICES_PER_MTOK[key]
    return (
        usage.input_tokens * p_in
        + usage.output_tokens * p_out
        + usage.cache_creation_input_tokens * p_write
        + usage.cache_read_input_tokens * p_read
    ) / 1e6


@dataclass
class Completion:
    """One assistant turn.

    Attributes:
        content: the assistant content blocks as dicts, to be appended to the conversation
            unchanged (thinking blocks included).
        tool_calls: the tool invocations to execute, in order.
        text: the text blocks, joined.
        thinking: summarized reasoning, joined (empty when the backend returns none).
        stop_reason: ``"end_turn" | "tool_use" | "max_tokens" | "refusal" | …``.
        usage: tokens and cost of this request.
        model: the model that produced the turn.
        stop_details: refusal details when ``stop_reason == "refusal"``.
        request_id: provider request id (for support tickets).
    """

    content: list[dict[str, Any]]
    tool_calls: list[ToolCall] = field(default_factory=list)
    text: str = ""
    thinking: str = ""
    stop_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    model: str | None = None
    stop_details: dict[str, Any] | None = None
    request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["usage"] = self.usage.to_dict()
        return d

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> Completion:
        return Completion(
            content=list(d.get("content") or []),
            tool_calls=[ToolCall(**t) for t in d.get("tool_calls") or []],
            text=d.get("text", ""),
            thinking=d.get("thinking", ""),
            stop_reason=d.get("stop_reason"),
            usage=Usage.from_dict(d.get("usage")),
            model=d.get("model"),
            stop_details=d.get("stop_details"),
            request_id=d.get("request_id"),
        )


def completion_from_blocks(
    blocks: Sequence[Mapping[str, Any]],
    *,
    stop_reason: str | None = None,
    usage: Usage | None = None,
    model: str | None = None,
    stop_details: dict[str, Any] | None = None,
    request_id: str | None = None,
) -> Completion:
    """Build a :class:`Completion` from content-block dicts.

    Fallback boundaries are honoured: blocks before the last ``fallback`` block other than text
    belong to a declined attempt and are neither echoed nor executed; ``fallback`` markers are
    dropped.
    """
    blocks = [dict(b) for b in blocks]
    last_fb = max((i for i, b in enumerate(blocks) if b.get("type") == "fallback"), default=-1)
    content = []
    for i, b in enumerate(blocks):
        t = b.get("type")
        if t == "fallback":
            continue
        if i < last_fb and t != "text":
            continue
        content.append(b)
    calls = [
        ToolCall(str(b["id"]), str(b["name"]), dict(b.get("input") or {}))
        for b in content
        if b.get("type") == "tool_use"
    ]
    text = "\n\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
    thinking = "\n\n".join(
        b.get("thinking", "") for b in content if b.get("type") == "thinking" and b.get("thinking")
    ).strip()
    return Completion(
        content=content,
        tool_calls=calls,
        text=text,
        thinking=thinking,
        stop_reason=stop_reason,
        usage=usage or Usage(),
        model=model,
        stop_details=stop_details,
        request_id=request_id,
    )


@runtime_checkable
class LLMBackend(Protocol):
    """What the loop needs from a language model."""

    name: str

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> Completion:  # pragma: no cover - protocol
        ...


# =============================================================================================
# images
# =============================================================================================
def _png_size(data: bytes) -> tuple[int, int] | None:
    if data[:8] != b"\x89PNG\r\n\x1a\n" or len(data) < 24:
        return None
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def _downscale_png(data: bytes, max_width: int) -> bytes:
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(data))
        w, h = im.size
        im = im.resize((max_width, max(1, round(h * max_width / w))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        pass
    try:
        import matplotlib.image as mpimg

        arr = mpimg.imread(io.BytesIO(data), format="png")
        step = int(math.ceil(arr.shape[1] / max_width))
        buf = io.BytesIO()
        mpimg.imsave(buf, arr[::step, ::step], format="png")
        return buf.getvalue()
    except Exception:  # noqa: BLE001 - keep the original image
        return data


def image_block(path: str | Path, max_width: int = MAX_IMAGE_WIDTH) -> dict[str, Any]:
    """A base64 PNG image block, downscaled to at most ``max_width`` pixels wide.

    Example::

        block = image_block("figures/v1_panel.png")
        block["source"]["media_type"]         # 'image/png'
    """
    data = Path(path).read_bytes()
    size = _png_size(data)
    if size and size[0] > max_width:
        data = _downscale_png(data, max_width)
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.standard_b64encode(data).decode("ascii"),
        },
    }


# =============================================================================================
# Anthropic
# =============================================================================================
def _is_retryable(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in RETRY_STATUS or status >= 500
    try:
        import anthropic

        if isinstance(exc, anthropic.APIConnectionError | anthropic.OverloadedError):
            return True
    except ImportError:  # pragma: no cover
        pass
    name = type(exc).__name__
    return name in {"APIConnectionError", "APITimeoutError", "OverloadedError"}


def _retry_after(exc: BaseException) -> float | None:
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None)
    if headers is None:
        return None
    try:
        v = headers.get("retry-after")
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _block_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, Mapping):
        return dict(block)
    dump = getattr(block, "model_dump", None)
    if callable(dump):
        return dump(mode="json", exclude_none=True, by_alias=True)
    return dict(vars(block))


class AnthropicBackend:
    """Claude through the Anthropic Messages API.

    Args:
        model: model id (default ``"claude-opus-5-5"``).
        effort: ``output_config.effort`` (``"low" … "max"``; ``None`` = API default).
        thinking_display: adaptive thinking with ``"summarized"`` reasoning in the transcript,
            ``"omitted"``, or ``None`` to leave ``thinking`` unset.
        cache_system: cache breakpoint on the static system prompt.
        cache_messages: automatic caching of the growing conversation.
        fallbacks: server-side refusal fallbacks (``"default"`` enables them; off by default).
        temperature: sent only when given (current models fix their sampling and reject it).
        max_retries: attempts after the first on retryable errors.
        timeout: per-request timeout in seconds (requests are streamed).
        client: an ``anthropic.Anthropic``-compatible client (tests); default: a client built
            from ``ANTHROPIC_API_KEY``.

    Example::

        backend = AnthropicBackend("claude-opus-5-5", effort="high")
        reply = backend.complete(system="...", messages=[{"role": "user", "content": "hi"}],
                                 tools=[], max_tokens=1024)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        effort: str | None = "high",
        thinking_display: str | None = "summarized",
        cache_system: bool = True,
        cache_messages: bool = True,
        fallbacks: str | None = None,
        temperature: float | None = None,
        max_retries: int = 6,
        timeout: float = 900.0,
        client: Any = None,
    ) -> None:
        self.model = str(model)
        self.effort = effort
        self.thinking_display = thinking_display
        self.cache_system = cache_system
        self.cache_messages = cache_messages
        self.fallbacks = fallbacks
        self.temperature = temperature
        self.max_retries = int(max_retries)
        self.name = f"anthropic:{self.model}"
        if client is None:
            key = os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise LLMError(
                    "ANTHROPIC_API_KEY is not set; export it to use the Anthropic backend, or run "
                    "with a mock backend (--mock)"
                )
            try:
                import anthropic
            except ImportError as e:
                raise LLMError(
                    "the Anthropic backend needs the 'anthropic' package: pip install "
                    "'nefi[scientist]'"
                ) from e
            client = anthropic.Anthropic(api_key=key, max_retries=0, timeout=timeout)
        self._client = client

    def request_kwargs(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> dict[str, Any]:
        """The keyword arguments of one request (without the fallback options)."""
        sys_block: Any = system
        if self.cache_system:
            sys_block = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        kw: dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(max_tokens),
            "system": sys_block,
            "messages": messages,
        }
        if tools:
            kw["tools"] = tools
        if self.cache_messages:
            kw["cache_control"] = {"type": "ephemeral"}
        if self.effort:
            kw["output_config"] = {"effort": self.effort}
        if self.thinking_display:
            kw["thinking"] = {"type": "adaptive", "display": self.thinking_display}
        if self.temperature is not None:
            kw["extra_body"] = {"temperature": float(self.temperature)}
        return kw

    def _send(self, kw: dict[str, Any]) -> Any:
        if self.fallbacks:
            stream = self._client.beta.messages.stream(
                **kw, betas=[FALLBACK_BETA], fallbacks=self.fallbacks
            )
        else:
            stream = self._client.messages.stream(**kw)
        with stream as s:
            return s.get_final_message()

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> Completion:
        kw = self.request_kwargs(
            system=system, messages=messages, tools=tools, max_tokens=max_tokens
        )
        attempt = 0
        while True:
            try:
                msg = self._send(kw)
                break
            except Exception as e:  # noqa: BLE001 - classified below
                status = getattr(e, "status_code", None)
                if self.fallbacks and status == 400 and "fallback" in str(e).lower():
                    log.warning("server-side fallbacks unavailable (%s); continuing without", e)
                    self.fallbacks = None
                    continue
                if not _is_retryable(e) or attempt >= self.max_retries:
                    raise LLMError(f"{type(e).__name__}: {e}") from e
                delay = _retry_after(e) or min(60.0, 2.0 * 2**attempt) * (0.5 + random.random())
                attempt += 1
                log.warning(
                    "%s (attempt %d/%d); retrying in %.1f s",
                    type(e).__name__,
                    attempt,
                    self.max_retries,
                    delay,
                )
                time.sleep(delay)
        return self._completion(msg)

    def _completion(self, msg: Any) -> Completion:
        model = str(getattr(msg, "model", None) or self.model)
        u = getattr(msg, "usage", None)
        usage = Usage(requests=1)
        iterations = list(getattr(u, "iterations", None) or []) if u is not None else []
        if iterations:
            for it in iterations:
                part = Usage(
                    input_tokens=int(getattr(it, "input_tokens", 0) or 0),
                    output_tokens=int(getattr(it, "output_tokens", 0) or 0),
                    cache_read_input_tokens=int(getattr(it, "cache_read_input_tokens", 0) or 0),
                    cache_creation_input_tokens=int(
                        getattr(it, "cache_creation_input_tokens", 0) or 0
                    ),
                )
                part.cost_usd = estimate_cost(str(getattr(it, "model", None) or model), part)
                usage.add(part)
        elif u is not None:
            usage.input_tokens = int(getattr(u, "input_tokens", 0) or 0)
            usage.output_tokens = int(getattr(u, "output_tokens", 0) or 0)
            usage.cache_read_input_tokens = int(getattr(u, "cache_read_input_tokens", 0) or 0)
            usage.cache_creation_input_tokens = int(
                getattr(u, "cache_creation_input_tokens", 0) or 0
            )
            usage.cost_usd = estimate_cost(model, usage)
        details = getattr(msg, "stop_details", None)
        if details is not None and not isinstance(details, dict):
            details = _block_dict(details)
        return completion_from_blocks(
            [_block_dict(b) for b in getattr(msg, "content", []) or []],
            stop_reason=getattr(msg, "stop_reason", None),
            usage=usage,
            model=model,
            stop_details=details,
            request_id=getattr(msg, "_request_id", None),
        )


# =============================================================================================
# mock and replay
# =============================================================================================
#: marker in the loop's request to call ``finish`` (the mock jumps to its finish step)
FINISH_MARKER = "[finish now]"

LITERAL_MODEL = '''"""Literal reading of the brief: pixel values are proportional to the emission,
so the measurement is the unknown image itself (up to noise)."""
import torch

PARAMS = {}
PRIOR = "nonnegative + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    return x
'''

REVISED_MODEL = '''"""The residual of the literal model concentrates at edges and is spatially
correlated: the optics blur the emission. Hypothesis: a Gaussian point-spread function of
unknown width, a detector gain and a constant offset (background)."""
import torch

PARAMS = {
    "sigma_psf": {"init": 2.5, "min": 0.3, "max": 4.0, "log": True},  # start wide
    "gain": {"init": 1.0, "min": 0.25, "max": 4.0, "log": True},
    "offset": {"init": 0.0, "min": -1.0, "max": 1.0},
}
PRIOR = "nonnegative + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"

RADIUS = 12  # three widths at the largest allowed sigma


def blur(x, sigma):
    """Separable Gaussian blur along every axis of x (zero padding)."""
    r = torch.arange(-RADIUS, RADIUS + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (r / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    y = x
    for axis in range(x.ndim):
        y = torch.movedim(y, axis, -1)
        shape = y.shape
        y = torch.nn.functional.conv1d(y.reshape(-1, 1, shape[-1]), k, padding=RADIUS)
        y = torch.movedim(y.reshape(shape), -1, axis)
    return y


def forward(x, p):
    return p["gain"] * blur(x, p["sigma_psf"]) + p["offset"]
'''


def default_script() -> list[Any]:
    """The built-in mock script: inspect, literal model, experiment, revised model (blur, gain,
    offset), experiment, compare, finish with the best model."""
    return [
        {
            "text": "Start by looking at the data.",
            "tool": "inspect_data",
            "input": {},
        },
        {
            "text": "Test the literal model of the brief first.",
            "tool": "propose_model",
            "input": {"source": LITERAL_MODEL},
        },
        {"tool": "run_experiment", "input": {"model_id": "$last"}},
        {
            "text": "Add a point-spread function, a gain and an offset.",
            "tool": "propose_model",
            "input": {"source": REVISED_MODEL},
        },
        {"tool": "run_experiment", "input": {"model_id": "$last"}},
        {"tool": "compare_models", "input": {}},
        {
            "tool": "finish",
            "input": {
                "model_id": "$best",
                "summary": "Compared the literal model with a blurred, gain- and offset-corrected "
                "model; kept the one with the best evidence.",
                "discovered_physics": "$params",
            },
        },
    ]


def _latest_result(messages: list[dict[str, Any]], key: str) -> Any:
    """Most recent value of ``key`` in a JSON tool result of the conversation."""
    for msg in reversed(messages):
        content = msg.get("content")
        if msg.get("role") != "user" or not isinstance(content, list):
            continue
        for block in reversed(content):
            if block.get("type") != "tool_result":
                continue
            inner = block.get("content")
            texts = (
                [inner]
                if isinstance(inner, str)
                else [b.get("text", "") for b in inner or [] if b.get("type") == "text"]
            )
            for t in texts:
                try:
                    data = json.loads(t)
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(data, dict) and data.get(key) not in (None, ""):
                    return data[key]
    return None


def _all_user_text(messages: list[dict[str, Any]]) -> str:
    parts = []
    for msg in messages:
        content = msg.get("content")
        if msg.get("role") != "user":
            continue
        if isinstance(content, str):
            parts.append(content)
        else:
            parts += [b.get("text", "") for b in content or [] if b.get("type") == "text"]
    return "\n".join(parts)


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        return "\n".join(b.get("text", "") for b in content or [] if b.get("type") == "text")
    return ""


class MockBackend:
    """Replays a script of tool calls; no network, no key.

    A script is a list of steps; a step is ``{"tool": name, "input": {...}, "text": "..."}``, a
    list of such dicts (several calls in one turn) or ``{"text": "..."}`` (a turn without tool
    calls). In inputs, ``"$last"`` becomes the id of the most recently proposed model, ``"$best"``
    the best model so far and ``"$params"`` a sentence with its parameter estimates. When the
    loop asks for ``finish`` (or the script runs out) the mock finishes with the best model.

    Args:
        script: steps (default :func:`default_script`), or a path to a JSON / YAML file.

    Example::

        backend = MockBackend()                       # literal model, then blur + gain + offset
        outcome = Scientist(task, backend, ScientistConfig(max_rounds=2)).run()
    """

    def __init__(self, script: Sequence[Any] | str | Path | None = None) -> None:
        if isinstance(script, str | Path):
            script = load_script(script)
        self.script: list[Any] = list(default_script() if script is None else script)
        self.position = 0
        self.calls = 0
        self.name = "mock"

    def _resolve(self, value: Any, messages: list[dict[str, Any]]) -> Any:
        if isinstance(value, dict):
            return {k: self._resolve(v, messages) for k, v in value.items()}
        if isinstance(value, list):
            return [self._resolve(v, messages) for v in value]
        if value == "$last":
            return _latest_result(messages, "model_id") or "v1"
        if value == "$best":
            best = _latest_result(messages, "best")
            if not best:
                m = re.findall(r"best so far: (v\d+)", _all_user_text(messages))
                best = m[-1] if m else None
            return best or _latest_result(messages, "model_id") or "v1"
        if value == "$params":
            params = _latest_result(messages, "best_params")
            if params:
                return "Estimated nuisance parameters: " + ", ".join(
                    f"{k} = {v:.3g}" if isinstance(v, int | float) else f"{k} = {v}"
                    for k, v in params.items()
                )
            return "No nuisance parameters were needed."
        return value

    def _finish_step(self) -> dict[str, Any]:
        for step in self.script:
            if isinstance(step, dict) and step.get("tool") == "finish":
                return step
        return {
            "tool": "finish",
            "input": {
                "model_id": "$best",
                "summary": "Script finished.",
                "discovered_physics": "$params",
            },
        }

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> Completion:
        self.calls += 1
        if FINISH_MARKER in _last_user_text(messages) or self.position >= len(self.script):
            step: Any = self._finish_step()
        else:
            step = self.script[self.position]
            self.position += 1
        steps = step if isinstance(step, list) else [step]
        blocks: list[dict[str, Any]] = []
        for i, s in enumerate(steps):
            if s.get("text"):
                blocks.append({"type": "text", "text": str(s["text"])})
            if s.get("tool"):
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": f"toolu_mock_{self.calls:03d}_{i}",
                        "name": str(s["tool"]),
                        "input": self._resolve(dict(s.get("input") or {}), messages),
                    }
                )
        has_tool = any(b["type"] == "tool_use" for b in blocks)
        return completion_from_blocks(
            blocks,
            stop_reason="tool_use" if has_tool else "end_turn",
            usage=Usage(requests=1),
            model="mock",
        )


def load_script(path: str | Path) -> list[Any]:
    """Read a mock script from JSON or YAML (a list of steps)."""
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() in (".yaml", ".yml"):
        import yaml

        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if isinstance(data, dict) and "steps" in data:
        data = data["steps"]
    if not isinstance(data, list):
        raise LLMError(f"{p}: a mock script is a list of steps")
    return data


class ReplayBackend:
    """Replays the model responses recorded in a ``transcript.jsonl``, in order.

    Tool results are recomputed by the loop (experiments are deterministic for a seed), so a
    replay reproduces a run without calling the model.

    Example::

        outcome = Scientist(task, ReplayBackend("runs/scientist/t/run1/transcript.jsonl")).run()
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.responses: list[Completion] = []
        for line in self.path.read_text().splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") == "llm_response":
                self.responses.append(Completion.from_dict(ev["completion"]))
        if not self.responses:
            raise LLMError(f"{self.path} has no recorded model responses")
        self.position = 0
        self.name = f"replay:{self.path.parent.name}"

    def complete(
        self,
        *,
        system: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        max_tokens: int,
    ) -> Completion:
        if self.position >= len(self.responses):
            raise LLMError(f"the transcript {self.path} has no more recorded responses")
        c = self.responses[self.position]
        self.position += 1
        return c


def make_backend(
    model: str | None = None,
    *,
    mock: bool | str | Path = False,
    replay: str | Path | None = None,
    **anthropic_kw: Any,
) -> LLMBackend:
    """Backend from command-line style options: ``replay`` > ``mock`` > Anthropic ``model``.

    Example::

        make_backend(mock=True).name                  # 'mock'
    """
    if replay:
        return ReplayBackend(replay)
    if mock:
        return MockBackend(None if mock is True else mock)
    return AnthropicBackend(model or DEFAULT_MODEL, **anthropic_kw)


__all__ = [
    "DEFAULT_MODEL",
    "FINISH_MARKER",
    "LITERAL_MODEL",
    "PRICES_PER_MTOK",
    "REVISED_MODEL",
    "AnthropicBackend",
    "Completion",
    "LLMBackend",
    "LLMError",
    "MockBackend",
    "ReplayBackend",
    "ToolCall",
    "Usage",
    "completion_from_blocks",
    "default_script",
    "estimate_cost",
    "image_block",
    "load_script",
    "make_backend",
]
