"""The lab notebook (markdown) and the transcript (JSON lines) of an investigation.

Both are append-only and flushed on every write, so an interrupted run still leaves a readable
record. The notebook is for people: hypotheses, model files, evidence tables, figures and
decisions in order. The transcript is for machines: one JSON object per event (session start,
model responses, tool calls and results, experiments, the end), with wall-clock time and the
seconds since the session started. Neither ever contains credentials.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    """Current UTC time, ISO 8601 with seconds."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cell(v: Any) -> str:
    if isinstance(v, float):
        s = f"{v:.4g}"
    elif isinstance(v, bool):
        s = "yes" if v else "no"
    elif v is None:
        s = "–"
    elif isinstance(v, Mapping):
        s = ", ".join(f"{k} = {_cell(x)}" for k, x in v.items()) or "–"
    else:
        s = str(v)
    return s.replace("|", "\\|").replace("\n", " ")


def markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None) -> str:
    """A markdown table of ``rows`` (dicts), columns in first-seen order unless given.

    Example::

        print(markdown_table([{"model": "v1", "score": 0.31}]))
    """
    if not rows:
        return "(none)"
    cols = list(columns or [])
    if not cols:
        for r in rows:
            cols.extend(k for k in r if k not in cols)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(_cell(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(out)


class Notebook:
    """Append-only markdown notebook at ``path``."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def write(self, text: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n\n")

    def heading(self, text: str, level: int = 2) -> None:
        self.write("#" * level + " " + text)

    def paragraph(self, text: str) -> None:
        if text and text.strip():
            self.write(text.strip())

    def quote(self, text: str, label: str | None = None) -> None:
        if not text or not text.strip():
            return
        lines = text.strip().splitlines()
        if label:
            lines[0] = f"**{label}:** {lines[0]}"
        self.write("\n".join("> " + ln if ln else ">" for ln in lines))

    def bullets(self, items: Mapping[str, Any] | Iterable[str]) -> None:
        if isinstance(items, Mapping):
            lines = [f"- **{k}**: {_cell(v)}" for k, v in items.items()]
        else:
            lines = [f"- {x}" for x in items]
        if lines:
            self.write("\n".join(lines))

    def table(
        self, rows: Sequence[Mapping[str, Any]], columns: Sequence[str] | None = None
    ) -> None:
        self.write(markdown_table(rows, columns))

    def code(self, source: str, lang: str = "python", summary: str | None = None) -> None:
        block = f"```{lang}\n{source.rstrip()}\n```"
        if summary:
            block = f"<details><summary>{summary}</summary>\n\n{block}\n\n</details>"
        self.write(block)

    def image(self, rel_path: str, alt: str = "") -> None:
        self.write(f"![{alt}]({rel_path})")

    def read(self) -> str:
        return self.path.read_text(encoding="utf-8") if self.path.is_file() else ""


class Transcript:
    """Append-only JSON-lines event log at ``path``.

    Args:
        path: the ``transcript.jsonl`` file.
        t0: epoch seconds of the session start (``t`` of each event counts from it).
    """

    def __init__(self, path: str | Path, t0: float | None = None) -> None:
        self.path = Path(path)
        self.t0 = time.time() if t0 is None else float(t0)

    def log(self, event: str, **data: Any) -> dict[str, Any]:
        rec = {"event": event, "time": now_iso(), "t": round(time.time() - self.t0, 3), **data}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec

    @staticmethod
    def read(path: str | Path) -> list[dict[str, Any]]:
        p = Path(path)
        if not p.is_file():
            return []
        return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


__all__ = ["Notebook", "Transcript", "markdown_table", "now_iso"]
