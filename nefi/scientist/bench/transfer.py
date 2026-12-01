"""Transfer test: a run's accepted model applied to a second recording of the instrument.

A forward model that describes the instrument predicts other recordings of that instrument; a
model of one recording's data does not (design §13). The transfer test takes the model a run
accepted, freezes its instrument parameters at the values fitted on the task and applies it to a
second recording of the same instrument; the predictive χ there is the discovery metric.

* **Per-scan parameters.** An entry of ``PARAMS`` may carry ``"per_scan": True`` for a quantity
  that legitimately changes between recordings (open-beam level, drift coefficients, ambient
  offset, flash amplitude, a time offset). Every other parameter describes the instrument and is
  frozen at its fitted value (:func:`freeze_params`: a box of ``FROZEN_WIDTH`` of its bracket
  around the value). Per-scan parameters keep their bracket and start at their fitted value.
  Constants of the model file stay as written: values read off the first recording do not
  follow the second one.
* ``reinvert`` (walnut, PVC): the field is inverted again on the second recording through the
  sandboxed runner, with the frozen model; reported are the predictive χ of the second
  recording's held-out slices (with its own data-derived σ) and its dataset labels (CT: PSNR /
  SSIM against the dense-scan reference; PVC: defect IoU / Dice against its mask).
* ``predict`` (lotus): no new fit. The field and every parameter fitted on the task predict the
  projections of the same scan that the task never used: the model's projector is rebuilt at
  their angles (:func:`set_fanbeam_angles`) and the forward is evaluated in a sandboxed process
  (:func:`predict_sandboxed`, with ``data_stat`` reading the predicted views of the second
  recording); χ uses that recording's own noise map when the task's noise is not known
  (:func:`recording_sigma`), else the task's σ.

The reinverted recording is a task of its own, so its χ use ITS noise map, estimated from its
data (:func:`nefi.scientist.runner.data_noise`), and ``data_stat`` in a model file reads its
data.

=========================  ==========  ======================================================
task                       mode        second recording (:data:`SECOND_RECORDINGS`)
=========================  ==========  ======================================================
``real_walnut_ct``         reinvert    the separate 1200-projection scan of the same walnut:
                                       120 views at 1.5 + 3 k degrees, between the task's
``real_lotus_ct``          predict     the 240 projections of the 360-projection scan the task
                                       never used (1 and 2 degrees after its views)
``real_pvc_thermography``  reinvert    PVC-Infrared sequence Z_014 (same camera, flash and
                                       plate type; other holes)
=========================  ==========  ======================================================

The fixed conditions are re-applied by their own rule: the literal and reference model files
and App. H are written for the second recording by the task generator (the walnut reference
reads the open-beam level of every projection off that scan's outer bins), with the reference's
and App. H's instrument parameters frozen at their fitted values (:data:`SECOND_RECORDINGS`
names the per-scan ones); the published direct methods (FBP, Tikhonov, TV, PPT, TSR) run again
on the second recording as published, and in ``predict`` mode their reconstruction is projected
at the new angles with the nominal projector.

Example::

    from nefi.scientist.bench.transfer import transfer_test
    res = transfer_test("real_walnut_ct", source, packet.params, "runs/x/transfer")
    res["transfer_chi"], res["transfer_psnr"]

``python -m nefi.scientist.bench.transfer WORKDIR`` is the sandboxed prediction step (internal).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...errors import ConfigError

#: version of the transfer results (a stored result of another version is redone)
TRANSFER_VERSION = 1
#: directory of a run's transfer test (next to its ``result.json``) and its result file
TRANSFER_DIR = "transfer"
TRANSFER_FILE = "transfer.json"
MODES: tuple[str, ...] = ("reinvert", "predict")
#: half-width of a frozen parameter's box, as a fraction of its bracket (in the parameter's own
#: coordinate: log space for ``log: true``)
FROZEN_WIDTH = 1e-6
#: wall-clock limit of one sandboxed prediction (s)
PREDICT_TIMEOUT = 600.0
#: top-level constants a transfer drops from a model file (a warm start names an experiment of
#: the first recording)
DROPPED_CONSTANTS: tuple[str, ...] = ("WARM_START",)
#: files of the sandboxed prediction step
PREDICT_JOB = "predict.json"
PREDICT_OUT = "prediction.npz"
PREDICT_ERROR = "predict_error.json"
VIEWS_FILE = "views.npz"
VIEWS_META = "views.json"
#: the keys of a transfer result that ``results.csv`` exports (``transfer_per_scan`` joined)
TRANSFER_COLUMNS: tuple[str, ...] = (
    "transfer_mode",
    "transfer_chi",
    "transfer_rmse",
    "transfer_chi_fit",
    "transfer_psnr",
    "transfer_ssim",
    "transfer_iou",
    "transfer_dice",
    "transfer_defects_detected",
    "transfer_defects_total",
    "transfer_per_scan",
    "transfer_error",
)


class TransferError(ConfigError):
    """A model cannot be applied to the second recording (e.g. no projector to re-aim)."""


# =============================================================================================
# the second recordings
# =============================================================================================
@dataclass
class SecondRecording:
    """How the second recording of a real task is made and used.

    Attributes:
        task: benchmark task name.
        mode: ``"reinvert"`` or ``"predict"``.
        description: the recording in one line (reports).
        build: ``(seed, size) -> TaskBundle`` (reinvert) or the dict of
            :func:`~.tasks.lotus_unused_views` (predict); reads ``$NEFI_DATA``.
        per_scan: the per-scan parameters of the fixed model-file conditions (``"oracle"``:
            the reference, ``"nefty_app_h"``); their files predate the ``per_scan`` flag.
    """

    task: str
    mode: str
    description: str
    build: Callable[[int, str], Any]
    per_scan: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _walnut(seed: int, size: str) -> Any:
    from .tasks import walnut_second_recording

    return walnut_second_recording(seed, size)


def _lotus(seed: int, size: str) -> Any:
    from .tasks import lotus_unused_views

    return lotus_unused_views(None, size)


def _pvc(seed: int, size: str) -> Any:
    from .tasks import pvc_second_recording

    return pvc_second_recording(seed, size)


SECOND_RECORDINGS: dict[str, SecondRecording] = {
    "real_walnut_ct": SecondRecording(
        "real_walnut_ct",
        "reinvert",
        "the separate 1200-projection scan of the same walnut: 120 views at 1.5 + 3 k degrees "
        "(between the task's views), binned like the task, its own open-beam levels",
        _walnut,
        {"oracle": ()},  # every parameter is the scanner's; the open-beam levels are re-read
    ),
    "real_lotus_ct": SecondRecording(
        "real_lotus_ct",
        "predict",
        "the 240 projections of the 360-projection scan that the task never used (1 and 2 "
        "degrees after its views), predicted by the field fitted on the task",
        _lotus,
    ),
    "real_pvc_thermography": SecondRecording(
        "real_pvc_thermography",
        "reinvert",
        "PVC-Infrared sequence Z_014: the same camera, flash and plate type, other holes; the "
        "task's window, binning and frame times",
        _pvc,
        {
            # flash energy x camera gain, the flash timing and the ambient level change per
            # recording; the camera pattern, the lamp profile and the back-face loss do not
            "oracle": ("gain", "flash_delay_s", "offset"),
            "nefty_app_h": ("gain", "offset"),
        },
    ),
}


def second_recording_for(task_name: str) -> SecondRecording | None:
    """The second recording registered for benchmark task ``task_name`` (``None``: none)."""
    return SECOND_RECORDINGS.get(str(task_name))


@dataclass
class PredictionViews:
    """Views of a recording that a fitted model predicts without a new fit (``predict`` mode).

    Attributes:
        data: ``(batches, views, bins)`` measured values, one batch per angle offset.
        angles_deg: the projector angles of every batch (degrees, projector convention).
        views: indices of the views in the recording.
        recording: description.
    """

    data: np.ndarray
    angles_deg: list[list[float]]
    views: list[list[int]] = field(default_factory=list)
    recording: str = ""

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float64)
        self.angles_deg = [[float(a) for a in row] for row in self.angles_deg]
        if self.data.ndim < 2 or len(self.angles_deg) != self.data.shape[0]:
            raise ConfigError(
                f"{self.data.shape[0] if self.data.ndim else 0} batches of views need as many "
                f"angle lists, got {len(self.angles_deg)}"
            )
        if any(len(a) != self.data.shape[1] for a in self.angles_deg):
            raise ConfigError(f"every batch needs {self.data.shape[1]} angles")

    @staticmethod
    def from_any(v: Any) -> PredictionViews:
        """From a :class:`PredictionViews`, the dict of :func:`~.tasks.lotus_unused_views` or a
        directory written by :meth:`save`."""
        if isinstance(v, PredictionViews):
            return v
        if isinstance(v, Mapping):
            return PredictionViews(
                v["data"], v["angles_deg"], list(v.get("views") or []), str(v.get("recording", ""))
            )
        return PredictionViews.load(v)

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / VIEWS_FILE, data=self.data, angles_deg=np.asarray(self.angles_deg))
        meta = {"views": self.views, "recording": self.recording}
        (d / VIEWS_META).write_text(json.dumps(meta, indent=1))
        return d

    @staticmethod
    def load(directory: str | Path) -> PredictionViews:
        d = Path(directory)
        if not (d / VIEWS_FILE).is_file():
            raise ConfigError(f"{d} holds no {VIEWS_FILE}")
        with np.load(d / VIEWS_FILE, allow_pickle=False) as z:
            data, angles = np.array(z["data"]), np.array(z["angles_deg"]).tolist()
        meta = json.loads((d / VIEWS_META).read_text()) if (d / VIEWS_META).is_file() else {}
        return PredictionViews(data, angles, meta.get("views") or [], meta.get("recording", ""))


def ensure_recording(directory: str | Path, task_name: str, seed: int = 0, size: str = "default"):
    """Build (once) and load the second recording of ``task_name`` in ``directory``: a task
    directory with its hidden part (``reinvert``) or the views of :class:`PredictionViews`
    (``predict``). Concurrent callers write to a temporary name and rename."""
    import shutil

    from ..task import Task

    spec = SECOND_RECORDINGS.get(task_name)
    if spec is None:
        raise ConfigError(f"no second recording is registered for task {task_name!r}")
    d = Path(directory)
    done = (d / VIEWS_FILE) if spec.mode == "predict" else (d / "hidden.yaml")
    if not done.is_file():
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_name(f"{d.name}.tmp{os.getpid()}")
        if tmp.exists():
            shutil.rmtree(tmp)
        made = spec.build(int(seed), size)
        if spec.mode == "predict":
            PredictionViews.from_any(made).save(tmp)
        else:
            made.to_task().save(tmp)
        if done.is_file():  # another process finished first: keep its copy
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            try:
                if d.exists():  # an incomplete copy
                    shutil.rmtree(d)
                os.replace(tmp, d)
            except OSError:  # another process won the race
                shutil.rmtree(tmp, ignore_errors=True)
    if spec.mode == "predict":
        return PredictionViews.load(d)
    return Task.load(d, hidden=True)


# =============================================================================================
# the model file: per-scan flags, frozen parameters, the projector's angles
# =============================================================================================
def _top_assign(tree: ast.Module, name: str) -> ast.Assign | ast.AnnAssign | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
                return stmt
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            if isinstance(stmt.target, ast.Name) and stmt.target.id == name:
                return stmt
    return None


def read_params(source: str) -> dict[str, dict[str, Any]]:
    """The literal ``PARAMS`` dict of a model file with every key (``per_scan`` included),
    parsed with :mod:`ast` and never executed (``{}`` without one)."""
    try:
        tree = ast.parse(source or "")
    except SyntaxError as e:
        raise TransferError(f"the model file does not parse: {e.msg} (line {e.lineno})") from e
    node = _top_assign(tree, "PARAMS")
    if node is None or node.value is None:
        return {}
    try:
        params = ast.literal_eval(node.value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as e:
        raise TransferError("PARAMS is not a literal dict") from e
    if not isinstance(params, dict):
        raise TransferError("PARAMS is not a dict")
    return {str(k): dict(v) if isinstance(v, Mapping) else {} for k, v in params.items()}


def per_scan_names(source: str) -> list[str]:
    """Names of the ``PARAMS`` entries flagged ``"per_scan": True`` (read with :mod:`ast`).

    Example::

        per_scan_names('PARAMS = {"i0": {"min": 1, "max": 9, "per_scan": True}, "bh": {...}}')
        # ['i0']
    """
    return [k for k, v in read_params(source).items() if v.get("per_scan") is True]


def _spans(source: str) -> tuple[bytes, list[int]]:
    raw = source.encode("utf-8")
    starts, pos = [0], 0
    for line in raw.splitlines(keepends=True):
        pos += len(line)
        starts.append(pos)
    return raw, starts


def _node_span(starts: list[int], node: ast.AST) -> tuple[int, int]:
    """Byte offsets of ``node`` in the UTF-8 source (ast columns are byte offsets)."""
    a = starts[node.lineno - 1] + node.col_offset  # type: ignore[attr-defined]
    b = starts[node.end_lineno - 1] + node.end_col_offset  # type: ignore[attr-defined]
    return a, b


def _splice(source: str, edits: list[tuple[int, int, str]]) -> str:
    raw = source.encode("utf-8")
    for a, b, text in sorted(edits, key=lambda e: e[0], reverse=True):
        raw = raw[:a] + text.encode("utf-8") + raw[b:]
    return raw.decode("utf-8")


def _num(v: float) -> str:
    return repr(float(v))


def _box(spec: Mapping[str, Any]) -> tuple[float, float, bool, float]:
    lo, hi = float(spec["min"]), float(spec["max"])
    log = bool(spec.get("log", False))
    init = spec.get("init")
    if init is None:
        init = math.sqrt(lo * hi) if log else 0.5 * (lo + hi)
    return lo, hi, log, float(init)


def freeze_params(
    source: str,
    fitted: Mapping[str, float] | None,
    per_scan: Iterable[str] | str | None = None,
    *,
    width: float = FROZEN_WIDTH,
) -> tuple[str, dict[str, Any]]:
    """The model file with its instrument parameters frozen at their fitted values.

    Every ``PARAMS`` entry not in ``per_scan`` gets the box ``value ± width × bracket`` (in log
    space for ``log: true``) with ``init = value``, so the optimizer cannot move it; per-scan
    entries keep their bracket and start at their fitted value. ``per_scan=None`` takes the
    file's ``"per_scan": True`` flags, ``"all"`` frees every parameter (a refit). The
    ``per_scan`` keys are dropped (the result validates under the model-file contract). A
    parameter without a fitted value keeps its ``init`` (listed under ``missing``).

    Returns:
        ``(source, record)`` with ``record = {"per_scan": [...], "frozen": {name: value},
        "free": {name: start}, "missing": [...], "unknown_per_scan": [...]}``.
    """
    params = read_params(source)
    fitted = {str(k): float(v) for k, v in (fitted or {}).items()}
    if per_scan is None:
        names = {k for k, v in params.items() if v.get("per_scan") is True}
    elif isinstance(per_scan, str):
        if per_scan != "all":
            raise ConfigError(f"per_scan must be a list of names or 'all', got {per_scan!r}")
        names = set(params)
    else:
        names = {str(n) for n in per_scan}
    record: dict[str, Any] = {
        "per_scan": sorted(n for n in names if n in params),
        "frozen": {},
        "free": {},
        "missing": [],
        "unknown_per_scan": sorted(n for n in names if n not in params),
    }
    if not params:
        return source, record
    lines = ["PARAMS = {"]
    for name, spec in params.items():
        lo, hi, log, init = _box(spec)
        v = fitted.get(name)
        if v is None or not math.isfinite(v):
            record["missing"].append(name)
            v = init
        v = min(max(float(v), lo), hi)
        if name in names:
            a, b, note = lo, hi, "per scan: fitted on this recording"
            record["free"][name] = v
        else:
            if log:
                e = float(width) * math.log(hi / lo)
                a, b = v * math.exp(-e), v * math.exp(e)
            else:
                d = float(width) * (hi - lo)
                a, b = v - d, v + d
            note = "frozen at the value fitted on the first recording"
            record["frozen"][name] = v
        entry = f'"init": {_num(v)}, "min": {_num(a)}, "max": {_num(b)}'
        if log:
            entry += ', "log": True'
        lines.append(f"    {json.dumps(name)}: {{{entry}}},  # {note}")
    lines.append("}")
    tree = ast.parse(source)
    node = _top_assign(tree, "PARAMS")
    _, starts = _spans(source)
    a, b = _node_span(starts, node)
    return _splice(source, [(a, b, "\n".join(lines))]), record


def drop_constants(source: str, names: Iterable[str] = DROPPED_CONSTANTS) -> tuple[str, list]:
    """Remove top-level assignments to ``names`` (default ``WARM_START``); returns the source
    and the names removed."""
    tree = ast.parse(source)
    _, starts = _spans(source)
    edits, removed = [], []
    for name in names:
        node = _top_assign(tree, name)
        if node is not None:
            edits.append((*_node_span(starts, node), f"# {name} removed for the transfer test"))
            removed.append(name)
    return (_splice(source, edits) if edits else source), removed


def _fanbeam_names(tree: ast.Module) -> set[str]:
    names = {"FanBeamOperator"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name == "FanBeamOperator" and a.asname:
                    names.add(a.asname)
    return names


def _list_text(values: Sequence[float], per_line: int = 10) -> str:
    rows = [
        ", ".join(f"{float(v):.12g}" for v in values[i : i + per_line])
        for i in range(0, len(values), per_line)
    ]
    return "[\n        " + ",\n        ".join(rows) + ",\n    ]"


def set_fanbeam_angles(source: str, angles_deg: Sequence[float]) -> tuple[str, int]:
    """Aim every ``FanBeamOperator(...)`` the model file builds at ``angles_deg``.

    The angle argument of each constructor call (``angles_deg=``, ``angles=`` in radians, or
    the second positional argument, in radians) is replaced by the new list; everything else
    in the file stays as written. Aliased imports (``from nefi.physics.fanbeam import
    FanBeamOperator as FB``) are followed.

    Returns:
        ``(source, number of constructor calls re-aimed)``.
    """
    tree = ast.parse(source)
    names = _fanbeam_names(tree)
    _, starts = _spans(source)
    deg = [float(a) for a in angles_deg]
    deg_text = _list_text(deg)
    rad_text = _list_text([math.radians(a) for a in deg])
    edits: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
        if name not in names:
            continue
        kws = {k.arg: k for k in node.keywords if k.arg}
        if "angles_deg" in kws:
            edits.append((*_node_span(starts, kws["angles_deg"].value), deg_text))
        elif "angles" in kws:
            edits.append((*_node_span(starts, kws["angles"].value), rad_text))
        elif len(node.args) >= 2:
            edits.append((*_node_span(starts, node.args[1]), rad_text))
    return (_splice(source, edits) if edits else source), len(edits)


def _recording_angles(task: Any) -> list[float] | None:
    """The projector angles of a CT recording (``known["angles_deg"]``), else ``None``."""
    known = task.data.known if task is not None else {}
    a = known.get("angles_deg")
    return [float(v) for v in a] if a is not None and "fod_mm" in known else None


def transfer_source(
    source: str,
    fitted: Mapping[str, float] | None,
    per_scan: Iterable[str] | str | None = None,
    *,
    angles_deg: Sequence[float] | None = None,
) -> tuple[str, dict[str, Any]]:
    """The model file of a transfer: ``WARM_START`` dropped, the projector re-aimed at
    ``angles_deg`` (CT), the instrument parameters frozen (:func:`freeze_params`).

    Raises:
        TransferError: angles are given but the file builds no ``FanBeamOperator``.
    """
    src, dropped = drop_constants(source)
    aimed = None
    if angles_deg is not None:
        src, aimed = set_fanbeam_angles(src, angles_deg)
        if aimed == 0:
            raise TransferError(
                "the model file builds no FanBeamOperator, so its projector cannot be aimed at "
                "the second recording's angles"
            )
    src, record = freeze_params(src, fitted, per_scan)
    record.update(angles_replaced=aimed, dropped=dropped)
    return src, record


# =============================================================================================
# the sandboxed prediction step
# =============================================================================================
def _lower_limits(limits: Mapping[str, Any]) -> None:
    """CPU time, file size and core dumps of this process (POSIX), as the runner does."""
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return

    def lower(which: int, value: int) -> None:
        soft, hard = resource.getrlimit(which)
        new_hard = value if hard == resource.RLIM_INFINITY else min(hard, value)
        try:
            resource.setrlimit(which, (min(value, new_hard), new_hard))
        except (ValueError, OSError):  # pragma: no cover - platform dependent
            pass

    if limits.get("cpu_seconds"):
        lower(resource.RLIMIT_CPU, int(math.ceil(float(limits["cpu_seconds"]))))
    if limits.get("file_size_mb"):
        lower(resource.RLIMIT_FSIZE, int(float(limits["file_size_mb"]) * 2**20))
    lower(resource.RLIMIT_CORE, 0)


def _predict_job(workdir: Path, job: Mapping[str, Any]) -> np.ndarray:
    from ...utils.device import resolve_device
    from ..model_spec import load_module, validate

    torch.use_deterministic_algorithms(True, warn_only=True)
    dev = resolve_device(job.get("device", "auto"))
    x = torch.as_tensor(np.load(workdir / job["field_file"]), dtype=torch.float32, device=dev)
    from .. import data_context

    params = {str(k): float(v) for k, v in (job.get("params") or {}).items()}
    data_files = list(job.get("data_files") or [])
    out = []
    for i, name in enumerate(job["models"]):
        src = (workdir / name).read_text()
        spec = validate(src)
        rec = data_files[i] if i < len(data_files) else None
        if rec:  # the second recording's views: what data_stat reads in this file
            data_context.set_recording(np.load(workdir / rec), device=dev)
        else:
            data_context.clear_recording()
        try:
            module = load_module(src, filename=f"model_transfer{i}.py", check=False)
            fwd = module.__dict__.get("forward")
            if not callable(fwd):
                raise ConfigError("the model file does not define a callable forward(x, p)")
            p = {
                k: torch.tensor(params.get(k, s.init), dtype=torch.float32, device=dev)
                for k, s in spec.params.items()
            }
            with torch.no_grad():
                y = fwd(x, p)
        finally:
            data_context.clear_recording()
        y = torch.view_as_real(y) if y.is_complex() else y
        out.append(y.detach().double().cpu().numpy())
    return np.stack(out)


def main(argv: list[str] | None = None) -> int:
    """``python -m nefi.scientist.bench.transfer WORKDIR``: evaluate the forward of the model
    files in ``WORKDIR/predict.json`` at a fixed field and parameters; writes
    ``prediction.npz`` or ``predict_error.json`` and returns 0 (2 when WORKDIR is unusable)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        sys.stderr.write("usage: python -m nefi.scientist.bench.transfer WORKDIR\n")
        return 2
    workdir = Path(args[0]).resolve()
    try:
        job = json.loads((workdir / PREDICT_JOB).read_text())
    except (OSError, ValueError) as e:
        sys.stderr.write(f"cannot read {workdir / PREDICT_JOB}: {e}\n")
        return 2
    _lower_limits(job.get("limits") or {})
    try:
        np.savez_compressed(workdir / PREDICT_OUT, prediction=_predict_job(workdir, job))
    except BaseException as e:  # noqa: BLE001 - every failure is reported to the caller
        from ..runner import short_traceback

        (workdir / PREDICT_ERROR).write_text(json.dumps({"error": short_traceback(e)}))
    return 0


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def predict_sandboxed(
    sources: Sequence[str],
    params: Mapping[str, float] | None,
    field_values: Any,
    workdir: str | Path,
    *,
    device: str = "auto",
    timeout: float = PREDICT_TIMEOUT,
    recordings: Sequence[Any] | None = None,
) -> np.ndarray:
    """``forward(field, params)`` of every model file in ``sources``, in a separate process.

    The same layers as an experiment (:mod:`nefi.scientist.sandbox`): the static allow-list is
    checked before anything starts, the process gets the runner's minimal environment, its own
    process group, CPU-time and file-size limits and a wall-clock timeout, and loads each file
    with restricted builtins and the import guard. ``recordings[i]`` (an array of the shape
    file ``i`` predicts; every entry observed) is the recording ``data_stat`` reads while file
    ``i`` is loaded and evaluated; without it ``data_stat`` raises.

    Returns:
        ``(len(sources), *prediction shape)`` float64.

    Raises:
        TransferError: an invalid file, a failed forward or a timeout.
    """
    from ..model_spec import check_source
    from ..sandbox import STDERR_FILE, STDOUT_FILE, SandboxLimits, sandbox_env

    work = Path(workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    for name in (PREDICT_OUT, PREDICT_ERROR):
        (work / name).unlink(missing_ok=True)
    models = []
    for i, src in enumerate(sources):
        _, errors = check_source(src)
        if errors:
            raise TransferError("invalid model file:\n" + "\n".join(f"- {e}" for e in errors))
        name = f"model_b{i}.py"
        (work / name).write_text(src)
        models.append(name)
    np.save(work / "field.npy", np.asarray(field_values, dtype=np.float32))
    data_files: list[str | None] = [None] * len(models)
    for i, rec in enumerate(recordings or []):
        if i < len(models) and rec is not None:
            data_files[i] = f"recording_b{i}.npy"
            np.save(work / data_files[i], np.asarray(rec, dtype=np.float64))
    lim = SandboxLimits(timeout=float(timeout))
    job = {
        "models": models,
        "data_files": data_files,
        "field_file": "field.npy",
        "params": {str(k): float(v) for k, v in (params or {}).items()},
        "device": str(device),
        "limits": {"cpu_seconds": lim.resolved_cpu_seconds(), "file_size_mb": lim.file_size_mb},
    }
    (work / PREDICT_JOB).write_text(json.dumps(job, indent=1))
    cmd = [sys.executable, "-m", "nefi.scientist.bench.transfer", str(work)]
    with open(work / STDOUT_FILE, "wb") as out, open(work / STDERR_FILE, "wb") as err:
        proc = subprocess.Popen(
            cmd,
            cwd=str(work),
            env=sandbox_env(work, device),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=float(timeout))
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.wait()
            raise TransferError(
                f"the prediction exceeded {timeout:.0f} s and was stopped"
            ) from None
    if (work / PREDICT_ERROR).is_file():
        raise TransferError(json.loads((work / PREDICT_ERROR).read_text()).get("error", "failed"))
    if not (work / PREDICT_OUT).is_file():
        tail = (work / STDERR_FILE).read_text(errors="replace").splitlines()[-10:]
        raise TransferError(
            f"the prediction step stopped without output (exit code {proc.returncode})"
            + ("; stderr:\n" + "\n".join(tail) if tail else "")
        )
    with np.load(work / PREDICT_OUT, allow_pickle=False) as z:
        return np.array(z["prediction"], dtype=np.float64)


# =============================================================================================
# the transfer test
# =============================================================================================
def _as_task(t: Any):
    from ..task import Task

    if isinstance(t, Task):
        return t
    if hasattr(t, "to_task") and callable(t.to_task):
        return t.to_task()
    return Task.load(Path(t), hidden=True)


def _recording_text(recording: Any) -> str | None:
    """The ``recording`` description a second-recording bundle or task carries."""
    meta = getattr(recording, "meta", None)
    if isinstance(meta, Mapping) and meta.get("recording"):
        return str(meta["recording"])
    hidden = getattr(recording, "hidden", None)
    extra = getattr(hidden, "extra", None) if hidden is not None else None
    if isinstance(extra, Mapping) and extra.get("recording"):
        return str(extra["recording"])
    return None


def _field_array(f: Any) -> np.ndarray:
    """A field from an array, a tensor or a ``recon.npz`` path."""
    if f is None:
        raise ConfigError("predict mode needs the field fitted on the task (field=)")
    if isinstance(f, str | Path):
        with np.load(Path(f), allow_pickle=False) as z:
            return np.array(z["field"], dtype=np.float64)
    if torch.is_tensor(f):
        return f.detach().cpu().double().numpy()
    return np.asarray(f, dtype=np.float64)


def _finite_or_none(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _scores(res: Mapping[str, Any]) -> dict[str, Any]:
    """The transfer keys of an :func:`~.evaluate.evaluate` result on the second recording."""
    return {
        "transfer_chi": res.get("predictive_chi"),
        "transfer_rmse": res.get("predictive_rmse"),
        "transfer_chi_fit": res.get("chi_fit"),
        "transfer_psnr": res.get("psnr"),
        "transfer_ssim": res.get("ssim"),
        "transfer_iou": res.get("iou_2d"),
        "transfer_dice": res.get("dice_2d"),
        "transfer_precision": res.get("precision_2d"),
        "transfer_recall": res.get("recall_2d"),
        "transfer_defects_detected": res.get("defects_detected"),
        "transfer_defects_total": res.get("defects_total"),
        "sigma_ref": res.get("sigma_ref"),
    }


def _reinvert(
    source: str | None,
    fitted: Mapping[str, float],
    per_scan: Iterable[str] | str | None,
    recording: Any,
    out: Path,
    *,
    method: str | None,
    seed: int,
    device: str,
    budget: Any,
    timeout: float,
) -> dict[str, Any]:
    from .baselines import run_fixed_model
    from .evaluate import evaluate
    from .human import run_human_baseline

    rec_task = _as_task(recording)
    if method is not None:
        run_human_baseline(
            method, rec_task, out, seed, budget=budget, device=device, timeout=timeout
        )
        res = evaluate(rec_task, out / "experiment", rounds_detail=False)
        return {**_scores(res), "params": res.get("params") or {}, "error": res.get("error")}
    if not source:
        raise ConfigError("a transfer needs the model file (or a human baseline's method=)")
    src, record = transfer_source(source, fitted, per_scan, angles_deg=_recording_angles(rec_task))
    run_fixed_model(
        rec_task, src, out, budget, seed, model_id="transfer", device=device, timeout=timeout
    )
    res = evaluate(rec_task, out / "experiment", source=src, rounds_detail=False)
    params = res.get("params") or {}
    return {
        **_scores(res),
        "per_scan": record["per_scan"],
        "frozen": record["frozen"],
        "refitted": {k: params.get(k) for k in record["per_scan"]},
        "missing": record["missing"],
        "unknown_per_scan": record["unknown_per_scan"],
        "angles_replaced": record["angles_replaced"],
        "dropped": record["dropped"],
        "params": params,
        "source_sha256": hashlib.sha256(src.encode()).hexdigest(),
        "error": res.get("error"),
    }


def _sigma(task: Any) -> float:
    from .evaluate import reference_sigma

    return float(np.mean(reference_sigma(task)))


def recording_sigma(first: Any, data: np.ndarray) -> tuple[np.ndarray | float, str]:
    """The σ of the predictive χ on the views of a second recording (``predict`` mode): when
    the task's noise is not known, the noise map of THAT recording, estimated from its own
    data (:func:`nefi.scientist.noise.estimate_noise_level_function` over every batch of
    views; σ per entry from the local level); otherwise the task's reference σ as before.
    Returns ``(σ, source)``."""
    from ..noise import estimate_noise_level_function

    if first.data.noise_std is not None or first.data.noise_model is not None:
        return _sigma(first), "the task's reference σ"
    d = np.asarray(data, dtype=np.float64)
    nlf = estimate_noise_level_function(d)
    return nlf.sigma_map(d), f"the second recording's own {nlf.source}"


def _predict(
    source: str | None,
    fitted: Mapping[str, float],
    field_values: np.ndarray,
    views: PredictionViews,
    first: Any,
    out: Path,
    *,
    method: str | None,
    device: str,
    timeout: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if method is not None:
        from .human import HUMAN_BASELINES, ct_predict_at

        if HUMAN_BASELINES[method].family != "ct":
            raise ConfigError(f"{method!r} predicts no data (no transfer χ)")
        pred = np.stack([ct_predict_at(first, field_values, a, device) for a in views.angles_deg])
        record: dict[str, Any] = {"per_scan": []}
    else:
        if not source:
            raise ConfigError("a prediction needs the model file (or a human baseline's method=)")
        src, dropped = drop_constants(source)
        # every parameter at its fitted value; the per_scan keys go (the file must validate)
        src, _ = freeze_params(src, fitted, "all")
        sources = []
        for a in views.angles_deg:
            s, aimed = set_fanbeam_angles(src, a)
            if aimed == 0:
                raise TransferError(
                    "the model file builds no FanBeamOperator, so its projector cannot be aimed "
                    "at the views to predict"
                )
            sources.append(s)
        pred = predict_sandboxed(
            sources,
            fitted,
            field_values,
            out / "predict",
            device=device,
            timeout=timeout,
            recordings=list(views.data),  # data_stat of batch b reads the views of batch b
        )
        record = {"per_scan": [], "dropped": dropped, "angles_replaced": aimed}
    if pred.shape != views.data.shape:
        raise TransferError(
            f"the model predicts {tuple(pred.shape[1:])} per batch of views, the recording has "
            f"{tuple(views.data.shape[1:])}"
        )
    sigma, sigma_text = recording_sigma(first, views.data)
    record["sigma_ref_source"] = sigma_text
    r = (views.data - pred) / sigma
    if not np.isfinite(r).all():
        raise TransferError("the prediction has non-finite values")
    per_view = np.sqrt(np.mean(r**2, axis=-1))  # (batches, views)
    flat = [
        (float(per_view[b, k]), int(views.views[b][k]) if views.views else k, b)
        for b in range(per_view.shape[0])
        for k in range(per_view.shape[1])
    ]
    worst = sorted(flat, reverse=True)[:5]
    np.savez_compressed(
        out / "prediction.npz",
        data=views.data,
        prediction=pred,
        angles_deg=np.asarray(views.angles_deg),
        views=np.asarray(views.views if views.views else [], dtype=np.int64),
    )
    return {
        "transfer_chi": float(np.sqrt(np.mean(r**2))),
        "transfer_rmse": float(np.sqrt(np.mean((views.data - pred) ** 2))),
        "transfer_chi_batches": [float(np.sqrt(np.mean(r[b] ** 2))) for b in range(r.shape[0])],
        "transfer_worst_views": [{"view": v, "batch": b, "chi": c} for c, v, b in worst],
        "n_views": int(views.data.shape[0] * views.data.shape[1]),
        "sigma_ref": float(np.mean(sigma)),
        "params": {str(k): float(v) for k, v in (fitted or {}).items()},
        "predict_seconds": time.perf_counter() - t0,
        **record,
    }


def transfer_test(
    task_name: str,
    model_source: str | None,
    fitted_params: Mapping[str, float] | None,
    out_dir: str | Path,
    mode: str | None = None,
    *,
    field: Any = None,
    per_scan: Iterable[str] | str | None = None,
    method: str | None = None,
    task: Any = None,
    recording: Any = None,
    seed: int = 0,
    size: str = "default",
    device: str = "auto",
    budget: str | int | None = None,
    timeout: float | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Apply a fitted model to the second recording of ``task_name`` and score it there.

    Args:
        task_name: benchmark task (:data:`SECOND_RECORDINGS`), or any name with ``recording``.
        model_source: the accepted model file (``None`` with ``method``).
        fitted_params: its parameters as fitted on the task (natural units).
        out_dir: output directory (``transfer.json``, ``task/`` and ``experiment/`` or
            ``predict/`` and ``prediction.npz``).
        mode: ``"reinvert"`` or ``"predict"`` (default: the task's).
        field: ``predict``: the field fitted on the task (array or ``recon.npz`` path).
        per_scan: parameters refitted on the second recording (``reinvert``): ``None`` takes the
            file's ``"per_scan": True`` flags, a list names them, ``"all"`` frees every one.
        method: a direct human baseline (:data:`~.human.HUMAN_BASELINES`) instead of a model
            file: re-run on the second recording (``reinvert``) or its reconstruction
            (``field``) projected at the new angles (``predict``, CT).
        task: the task with its hidden part (``predict``: σ and, for a method, the geometry;
            default: generated from ``$NEFI_DATA``).
        recording: the second recording (a task / bundle / directory for ``reinvert``, a
            :class:`PredictionViews` or its dict for ``predict``; default: built from
            ``$NEFI_DATA``).
        seed: inversion seed. size: task size of the generated recordings.
        device: device of the inversion or prediction. budget: replaces the task budget.
        timeout: wall-clock limit of the inversion / prediction (s).
        label: the condition, recorded in the result.

    Returns:
        The result (also written to ``out_dir/transfer.json``): ``ok``, ``error``,
        ``transfer_chi`` (RMS of (data − prediction) / σ over the second recording's held-out
        slices, or over every predicted view), ``transfer_rmse``, ``transfer_psnr`` /
        ``transfer_ssim`` (CT, reinvert), ``transfer_iou`` / ``transfer_dice`` /
        ``transfer_defects_detected`` (PVC), ``per_scan``, ``frozen``, ``refitted``,
        ``sigma_ref``, ``seconds``.
    """
    from .baselines import FIXED_TIMEOUT
    from .evaluate import write_result

    t0 = time.perf_counter()
    spec = SECOND_RECORDINGS.get(str(task_name))
    mode = str(mode or (spec.mode if spec is not None else "reinvert"))
    if mode not in MODES:
        raise ConfigError(f"mode must be one of {MODES}, got {mode!r}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    limit = float(FIXED_TIMEOUT if timeout is None else timeout)
    base: dict[str, Any] = {
        "version": TRANSFER_VERSION,
        "task": str(task_name),
        "condition": label,
        "method": method,
        "mode": mode,
        "recording": spec.description if spec is not None else "",
        "seed": int(seed),
        "fitted_params": {str(k): float(v) for k, v in (fitted_params or {}).items()},
    }
    try:
        if recording is None:
            if spec is None:
                raise ConfigError(
                    f"no second recording is registered for {task_name!r}; pass recording="
                )
            recording = spec.build(int(seed), size)
        if mode == "reinvert":
            if isinstance(recording, str | Path):
                recording = _as_task(recording)
            base["recording"] = _recording_text(recording) or base["recording"]
            res = _reinvert(
                model_source,
                fitted_params or {},
                per_scan,
                recording,
                out,
                method=method,
                seed=int(seed),
                device=device,
                budget=budget,
                timeout=limit,
            )
        else:
            views = PredictionViews.from_any(recording)
            base["recording"] = views.recording or base["recording"]
            from .tasks import make_task

            first = _as_task(task) if task is not None else make_task(task_name, int(seed), size)
            res = _predict(
                model_source,
                fitted_params or {},
                _field_array(field),
                views,
                first,
                out,
                method=method,
                device=device,
                timeout=min(limit, PREDICT_TIMEOUT) if timeout is None else limit,
            )
        result = {**base, **res}
        ok = res.get("error") is None
        if method is None:  # a model file must predict; a direct method may only have labels
            ok = ok and _finite_or_none(res.get("transfer_chi")) is not None
        result["ok"] = ok
    except Exception as e:  # noqa: BLE001 - a failed transfer is a result, not a crash
        result = {**base, "ok": False, "error": f"{type(e).__name__}: {e}"}
    result.setdefault("error", None)
    result["seconds"] = time.perf_counter() - t0
    write_result(out / TRANSFER_FILE, result)
    return result


# =============================================================================================
# a finished run (campaign and command line)
# =============================================================================================
def run_condition(run: Any) -> str:
    """The benchmark condition of a run: a human baseline's ``method.json``, ``"agent"`` for a
    session, else the experiment's model id (``literal`` / ``oracle`` / ``nefty_app_h``)."""
    if run.method is not None and run.method.get("condition"):
        return str(run.method["condition"])
    if run.outcome is not None:
        return "agent"
    return str(run.model_id or "model")


def transfer_run(
    task: Any,
    run: str | Path,
    out_dir: str | Path | None = None,
    *,
    condition: str | None = None,
    recording: Any = None,
    per_scan: Iterable[str] | str | None = None,
    seed: int | None = None,
    size: str = "default",
    device: str = "auto",
    budget: str | int | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """The transfer test of one finished run: an agent session, a fixed model file or a human
    baseline (its run or experiment directory), with the first recording's hidden task.

    The model, its fitted parameters and field are those :func:`~.evaluate.evaluate` scores
    (the ``finish`` model, else the best one). Agent models refit the parameters their file
    flags ``per_scan`` (or ``per_scan``); the literal model, the reference and App. H are the
    files the task generator writes for the second recording, with the reference's and App.
    H's instrument parameters frozen (:data:`SECOND_RECORDINGS`); direct human methods run
    again. Writes ``out_dir/transfer.json`` (default ``RUN/transfer``).
    """
    from .baselines import literal_source, oracle_source
    from .evaluate import _hidden_task, _normalize
    from .human import HUMAN_BASELINES, human_source

    t = _hidden_task(task)
    name = str(t.hidden.extra.get("benchmark_task", t.name))
    r = _normalize(Path(run), None)
    cond = str(condition or run_condition(r))
    out = Path(out_dir) if out_dir is not None else Path(run) / TRANSFER_DIR
    s = int(t.meta.get("seed", 0) if seed is None else seed)
    spec = SECOND_RECORDINGS.get(name)
    if spec is None:
        raise ConfigError(f"no second recording is registered for task {name!r}")
    kw: dict[str, Any] = dict(
        task=t, seed=s, size=size, device=device, budget=budget, timeout=timeout, label=cond
    )
    if r.packet is None or not r.packet.ok:
        from .evaluate import write_result

        out.mkdir(parents=True, exist_ok=True)
        res = {
            "version": TRANSFER_VERSION,
            "task": name,
            "condition": cond,
            "mode": spec.mode,
            "ok": False,
            "error": "the run has no successful model to transfer",
        }
        write_result(out / TRANSFER_FILE, res)
        return res
    human = HUMAN_BASELINES.get(cond)
    if human is not None and human.kind == "direct":
        return transfer_test(
            name, None, {}, out, spec.mode, field=r.recon, method=cond, recording=recording, **kw
        )
    source, ps = r.source, per_scan
    if spec.mode == "reinvert" and cond in ("literal", "oracle", "nefty_app_h"):
        if recording is None:
            recording = spec.build(s, size)
        rec_task = _as_task(recording)
        recording = rec_task
        make = {"literal": literal_source, "oracle": oracle_source, "nefty_app_h": None}[cond]
        source = make(rec_task) if make is not None else human_source(cond, rec_task)
        if per_scan is None:
            ps = spec.per_scan.get(cond, ())
    return transfer_test(
        name,
        source,
        dict(r.packet.params),
        out,
        spec.mode,
        field=r.recon,
        per_scan=ps,
        recording=recording,
        **kw,
    )


def merge_transfer(row: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    """Add the transfer columns of ``run_dir/transfer/transfer.json`` to a result row (in
    place; ``transfer_per_scan`` joined with ``;``)."""
    p = Path(run_dir) / TRANSFER_DIR / TRANSFER_FILE
    if not p.is_file():
        return row
    try:
        t = json.loads(p.read_text())
    except (OSError, ValueError):
        return row
    row["transfer_mode"] = t.get("mode")
    for k in TRANSFER_COLUMNS:
        if k in t:
            row[k] = t[k]
    row["transfer_per_scan"] = ";".join(str(n) for n in t.get("per_scan") or [])
    row["transfer_error"] = t.get("error")
    row["transfer_recording"] = t.get("recording")
    row["transfer_chi_batches"] = t.get("transfer_chi_batches")
    return row


def transfer_fresh(run_dir: Path, result_file: str = "result.json") -> bool:
    """True when ``run_dir`` has a transfer result of this version that is newer than its
    ``result.json``."""
    p = Path(run_dir) / TRANSFER_DIR / TRANSFER_FILE
    if not p.is_file():
        return False
    try:
        t = json.loads(p.read_text())
    except (OSError, ValueError):
        return False
    res = Path(run_dir) / result_file
    newer = not res.is_file() or p.stat().st_mtime >= res.stat().st_mtime
    return int(t.get("version", -1)) == TRANSFER_VERSION and newer


__all__ = [
    "DROPPED_CONSTANTS",
    "FROZEN_WIDTH",
    "MODES",
    "SECOND_RECORDINGS",
    "TRANSFER_COLUMNS",
    "TRANSFER_DIR",
    "TRANSFER_FILE",
    "PredictionViews",
    "SecondRecording",
    "TransferError",
    "drop_constants",
    "ensure_recording",
    "freeze_params",
    "merge_transfer",
    "per_scan_names",
    "predict_sandboxed",
    "read_params",
    "recording_sigma",
    "run_condition",
    "second_recording_for",
    "set_fanbeam_angles",
    "transfer_fresh",
    "transfer_run",
    "transfer_source",
    "transfer_test",
]


if __name__ == "__main__":  # pragma: no cover - the sandboxed prediction step
    raise SystemExit(main())
