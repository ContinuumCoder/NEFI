"""Run agent-written model files in a separate, limited process.

:func:`run` is the only way model code is executed:

1. the static allow-list (:func:`nefi.scientist.model_spec.check_source`) is checked first; an
   invalid file never reaches a Python interpreter;
2. ``python -m nefi.scientist.runner WORKDIR`` starts in its own session (process group) with a
   minimal environment (no credentials: API keys, tokens and cloud variables are never passed),
   ``MPLBACKEND=Agg``, no stdin, stdout/stderr captured to ``WORKDIR/stdout.txt`` /
   ``stderr.txt``, and the working directory ``WORKDIR``;
3. the runner lowers its own resource limits before it loads the model: CPU time, file size and
   core dumps always, address space only when no CUDA device is visible (limiting it breaks the
   CUDA driver);
4. a wall-clock timeout kills the whole process group.

The runner writes ``WORKDIR/evidence.json`` even when the model raises; when the process dies
(timeout, CPU limit, memory, signal) :func:`run` synthesizes a failure packet. Model files also
execute with restricted builtins and an import guard inside the runner, so static checks,
runtime guards and process limits are layered — a defence in depth for code written by a
language model, not a jail for adversarial code: run campaigns under an account without access
to secrets.

Example::

    res = sandbox.run(EXAMPLE_SOURCE, "tasks/camera_blur", "runs/x/experiments/v1", timeout=600)
    res.packet.chi_holdout, res.packet.figures["panel"]
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .evidence import EvidencePacket
from .model_spec import check_source

JOB_FILE = "job.json"
MODEL_FILE = "model.py"
EVIDENCE_FILE = "evidence.json"
RECON_FILE = "recon.npz"
#: figures written by the runner (name -> file in the experiment directory)
FIGURE_FILES: dict[str, str] = {
    "panel": "panel.png",
    "panel_misfit": "panel_misfit.png",
    "residual_spectrum": "residual_spectrum.png",
    "fit_curve": "fit_curve.png",
}

#: environment variables passed to the runner (everything else is dropped)
PASSTHROUGH_ENV: tuple[str, ...] = (
    "PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
    "CUDA_HOME", "CUDA_PATH", "NEFI_DEVICE", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "VIRTUAL_ENV",
    "CONDA_PREFIX", "MPLCONFIGDIR", "XDG_CACHE_HOME", "SYSTEMROOT",
)  # fmt: skip
STDOUT_FILE = "stdout.txt"
STDERR_FILE = "stderr.txt"


@dataclass
class Job:
    """What the runner does (``job.json`` in the experiment directory)."""

    model_id: str
    task_dir: str
    model_file: str = MODEL_FILE
    seed: int = 0
    device: str = "auto"
    holdout: bool = True
    budget: str | int | None = None  # replaces the task budget when given
    figures: bool = True
    limits: dict[str, Any] = field(default_factory=dict)  # cpu_seconds, file_size_mb, memory_mb

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Job:
        names = {f.name for f in fields(Job)}
        return Job(**{k: v for k, v in d.items() if k in names})


@dataclass
class SandboxLimits:
    """Process limits of one experiment.

    Args:
        timeout: wall-clock seconds before the process group is killed.
        cpu_seconds: CPU-time limit (default ``timeout × threads + 60``; threads from
            ``OMP_NUM_THREADS`` or the CPU count).
        file_size_mb: largest file the runner may write (stdout/stderr included).
        memory_mb: address-space limit, applied only when no CUDA device is visible
            (``None``: no limit).
    """

    timeout: float = 900.0
    cpu_seconds: float | None = None
    file_size_mb: float = 512.0
    memory_mb: float | None = None

    def resolved_cpu_seconds(self) -> float:
        if self.cpu_seconds is not None:
            return float(self.cpu_seconds)
        threads = int(os.environ.get("OMP_NUM_THREADS") or os.cpu_count() or 1)
        return float(self.timeout) * max(1, threads) + 60.0


@dataclass
class SandboxResult:
    """Outcome of :func:`run`.

    Attributes:
        workdir: the experiment directory.
        model_id: model id.
        returncode: exit code of the runner (``None`` when it never started; negative = signal).
        timed_out: the wall-clock limit was hit.
        seconds: wall-clock duration.
        evidence: the ``evidence.json`` content (a failure packet when the runner wrote none).
        error: why the run produced no fit (``None`` when it did).
    """

    workdir: Path
    model_id: str
    returncode: int | None
    timed_out: bool
    seconds: float
    evidence: dict[str, Any]
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.evidence.get("ok"))

    @property
    def stdout_path(self) -> Path:
        return self.workdir / STDOUT_FILE

    @property
    def stderr_path(self) -> Path:
        return self.workdir / STDERR_FILE

    def tail(self, which: str = "stderr", n: int = 20) -> str:
        """Last ``n`` lines of the captured stdout or stderr."""
        p = self.stderr_path if which == "stderr" else self.stdout_path
        if not p.is_file():
            return ""
        return "\n".join(p.read_text(errors="replace").splitlines()[-n:])

    @property
    def packet(self) -> EvidencePacket:
        """The evidence packet, with figure and reconstruction paths made absolute."""
        p = EvidencePacket.from_dict(self.evidence)
        p.figures = {k: str((self.workdir / v).resolve()) for k, v in p.figures.items()}
        if p.recon:
            p.recon = str((self.workdir / p.recon).resolve())
        return p


def _nefi_root() -> str:
    import nefi

    return str(Path(nefi.__file__).resolve().parents[1])


def sandbox_env(workdir: str | Path, device: str = "auto", extra: dict[str, str] | None = None):
    """The minimal environment of the runner process (no credentials).

    Example::

        env = sandbox_env("/tmp/w")
        assert "ANTHROPIC_API_KEY" not in env and env["MPLBACKEND"] == "Agg"
    """
    env = {k: os.environ[k] for k in PASSTHROUGH_ENV if k in os.environ}
    paths = [_nefi_root()] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    tmp = Path(workdir) / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env.update(
        MPLBACKEND="Agg",
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        TMPDIR=str(tmp),
    )
    if device and device != "auto":
        env["NEFI_DEVICE"] = str(device)
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def _failure(workdir: Path, model_id: str, error: str, **kw: Any) -> SandboxResult:
    return SandboxResult(
        workdir=workdir,
        model_id=model_id,
        evidence=EvidencePacket.failure(model_id, error).to_dict(),
        error=error,
        **kw,
    )


def run(
    model_source: str,
    task_dir: str | Path,
    workdir: str | Path,
    timeout: float = 900.0,
    *,
    model_id: str = "model",
    seed: int = 0,
    device: str = "auto",
    holdout: bool = True,
    budget: str | int | None = None,
    figures: bool = True,
    limits: SandboxLimits | None = None,
    python: str | None = None,
    env: dict[str, str] | None = None,
) -> SandboxResult:
    """Run one experiment: ``model_source`` on the task in ``task_dir``, inside ``workdir``.

    Args:
        model_source: the model file (validated before anything runs).
        task_dir: task directory; only its public files are read.
        workdir: experiment directory (created; previous outputs are replaced).
        timeout: wall-clock limit in seconds (overrides ``limits.timeout``).
        model_id: id written into the evidence.
        seed: seed of the inversion.
        device: ``"auto"`` (``NEFI_DEVICE``, else CUDA when available, else CPU) or a device.
        holdout: hold out the task's hold-out entries (``False``: fit everything).
        budget: replaces the task budget (the model's ``BUDGET`` can still lower it).
        figures: draw the figures.
        limits: further process limits (:class:`SandboxLimits`).
        python: interpreter (default: the current one).
        env: extra environment variables for the runner.

    Returns:
        A :class:`SandboxResult`; ``result.packet`` is the evidence.
    """
    workdir = Path(workdir).resolve()
    lim = SandboxLimits(**{**(limits.__dict__ if limits else {}), "timeout": float(timeout)})
    _, errors = check_source(model_source, model_id=model_id)
    workdir.mkdir(parents=True, exist_ok=True)
    for name in (EVIDENCE_FILE, RECON_FILE, STDOUT_FILE, STDERR_FILE, *FIGURE_FILES.values()):
        (workdir / name).unlink(missing_ok=True)
    (workdir / MODEL_FILE).write_text(model_source if isinstance(model_source, str) else "")
    if errors:
        msg = "invalid model file:\n" + "\n".join(f"- {e}" for e in errors)
        return _failure(workdir, model_id, msg, returncode=None, timed_out=False, seconds=0.0)
    job = Job(
        model_id=model_id,
        task_dir=str(Path(task_dir).resolve()),
        model_file=MODEL_FILE,
        seed=int(seed),
        device=str(device),
        holdout=bool(holdout),
        budget=budget,
        figures=bool(figures),
        limits={
            "cpu_seconds": lim.resolved_cpu_seconds(),
            "file_size_mb": lim.file_size_mb,
            "memory_mb": lim.memory_mb,
        },
    )
    (workdir / JOB_FILE).write_text(json.dumps(job.to_dict(), indent=1))
    cmd = [python or sys.executable, "-m", "nefi.scientist.runner", str(workdir)]
    t0 = time.perf_counter()
    timed_out = False
    with open(workdir / STDOUT_FILE, "wb") as out, open(workdir / STDERR_FILE, "wb") as err:
        proc = subprocess.Popen(
            cmd,
            cwd=str(workdir),
            env=sandbox_env(workdir, device, env),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            rc: int | None = proc.wait(timeout=lim.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            rc = proc.wait()
    seconds = time.perf_counter() - t0
    evidence = None
    if (workdir / EVIDENCE_FILE).is_file():
        try:
            evidence = json.loads((workdir / EVIDENCE_FILE).read_text())
        except (json.JSONDecodeError, OSError):
            evidence = None
    if timed_out:
        msg = (
            f"the experiment exceeded the wall-clock limit of {lim.timeout:.0f} s and was "
            "stopped; make the forward cheaper (vectorize loops, smaller kernels) or lower BUDGET"
        )
        return _failure(workdir, model_id, msg, returncode=rc, timed_out=True, seconds=seconds)
    if evidence is None:
        how = f"exit code {rc}"
        if rc is not None and rc < 0:
            try:
                name = signal.Signals(-rc).name
            except ValueError:
                name = str(-rc)
            hint = {
                "SIGXCPU": " (CPU-time limit)",
                "SIGXFSZ": " (output size limit)",
                "SIGKILL": " (killed; often the memory limit)",
                "SIGSEGV": " (crashed)",
            }.get(name, "")
            how = f"signal {name}{hint}"
        tail = _tail(workdir / STDERR_FILE)
        msg = f"the runner stopped without writing evidence ({how})" + (
            f"; last lines of stderr:\n{tail}" if tail else ""
        )
        return _failure(workdir, model_id, msg, returncode=rc, timed_out=False, seconds=seconds)
    return SandboxResult(
        workdir=workdir,
        model_id=model_id,
        returncode=rc,
        timed_out=False,
        seconds=seconds,
        evidence=evidence,
        error=None if evidence.get("ok") else evidence.get("error"),
    )


def _tail(path: Path, n: int = 15) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-n:])


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, AttributeError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


__all__ = [
    "FIGURE_FILES",
    "PASSTHROUGH_ENV",
    "Job",
    "SandboxLimits",
    "SandboxResult",
    "run",
    "sandbox_env",
]
