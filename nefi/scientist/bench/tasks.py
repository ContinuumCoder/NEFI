"""Hidden-physics benchmark tasks (``nefi.scientist`` design §9).

Each task is a one-shot inverse problem whose *brief* describes the instrument the way a user
would, while the data generator includes one mechanism the brief leaves out: the hidden physics.
A generator draws a ground truth from the seed, simulates the measurement with an independent,
finer or higher-fidelity simulator taken from the nefi instances (inverse-crime guard: the model
an agent writes never shares the data generator's discretization), applies the hidden mechanism
with the truth parameters of the table below, adds noise, and records in the hidden part of the
task everything the evaluation needs: the ground truth on the task grid, a one-sentence
description of the mechanism, the truth parameters, the scoring rubric and two reference model
files, ``literal_source`` (only what the brief says) and ``oracle_source`` (the true physics with
the hidden parameters as bounded ``PARAMS``; what a perfect agent would write).

=======================  ===================  =====================================  =============
task                     unknown              hidden mechanism                       truth
=======================  ===================  =====================================  =============
``camera_blur``          fluorescent pattern  Gaussian PSF + camera gain + offset    1.8 px, 1.3,
                                                                                     0.05
``camera_saturation``    radiance, 2 frames   smooth tanh saturation                 scale 1.5
``poisson_counts``       photon emission      Poisson counts (``NOISE="poisson"``)   8 counts
``nv_background``        sparse spin density  constant relaxation background + gain  0.15, 0.8
``thermal_psf``          diffusivity map      camera PSF + emissivity gain           1.2 px, 0.85
``ct_transmission``      attenuation map      Beer-Lambert: data are I0 exp(-R mu)   I0 = 1500
``holography_distance``  phase object         distances 12 um beyond the readings    42 / 72 um
``deconv_wrong_width``   binary target        PSF narrower than the stated 3.6 px    2.4 px
=======================  ===================  =====================================  =============

Example::

    from nefi.scientist.bench.tasks import make_task
    task = make_task("camera_blur", seed=0)            # 64 × 64; size="tiny" gives 16 × 16
    task.save("runs/tasks/camera_blur-seed0")          # public files + separate hidden files
    print(task.brief)

Sizes: ``"default"`` keeps one inversion at the default budget to about 1–3 minutes on a single
GPU (camera tasks 64², NV 24² × 16 frequencies, thermal 32² × 6 frames, CT 48² × 16 views,
holography 64² × 2 distances); ``"tiny"`` (≤ 16², a few frames / views) is for tests.

Real-instrument tasks (:data:`REAL_TASK_NAMES`; sections 9 and 10 below) are recordings read from
``$NEFI_DATA`` with nothing planted: flash thermography of a PVC plate and X-ray micro-CT of a
walnut and of a lotus root (raw detector readings / exported projections and the fan-beam
projector :class:`nefi.physics.fanbeam.FanBeamOperator`).
"""

from __future__ import annotations

import math
import os
import string
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ...bench.base import DataGenerator
from ...domain import Domain
from ...errors import ConfigError
from ...instances.deconvolution.data import BlurDataGenerator
from ...instances.deconvolution.phantoms import Painter, disk, ellipse, rectangle, render
from ...instances.deconvolution.psf import gaussian_psf
from ...instances.deconvolution.scenes import DeconvolutionScenes
from ...instances.holography import HolographyScenes
from ...instances.nv_relaxometry.data import NVDataGenerator
from ...instances.nv_relaxometry.operator import NVDirectSimulator
from ...instances.nv_relaxometry.physics import frequency_grid
from ...instances.nv_relaxometry.scenes import NVScenes
from ...instances.sparse_view_ct.radon import RadonOperator
from ...instances.sparse_view_ct.scenes import CTScenes
from ...operators.conv import FFTConvolution
from ...operators.pde import ExplicitHeatSimulator
from ...physics.fanbeam import FanBeamOperator, fbp
from ...physics.optics import HolographyOperator
from ...utils.tensor import resample

#: The benchmark tasks in table order.
TASK_NAMES: tuple[str, ...] = (
    "camera_blur",
    "camera_saturation",
    "poisson_counts",
    "nv_background",
    "thermal_psf",
    "ct_transmission",
    "holography_distance",
    "deconv_wrong_width",
)
SIZES: tuple[str, ...] = ("default", "tiny")
#: Agent-visible task names: they name the instrument, never the hidden mechanism.
PUBLIC_NAMES: dict[str, str] = {
    "camera_blur": "fluorescence_slide",
    "camera_saturation": "two_exposure_camera",
    "poisson_counts": "photon_counting_camera",
    "nv_background": "nv_relaxometry",
    "thermal_psf": "flash_thermography",
    "ct_transmission": "few_view_ct",
    "holography_distance": "inline_holography",
    "deconv_wrong_width": "resolution_target",
    "real_walnut_ct": "microct_walnut",
    "real_lotus_ct": "microct_lotus",
    "real_pvc_thermography": "flash_thermography_plate",
}
#: Tasks built from real instrument recordings (local files under ``$NEFI_DATA``, never
#: downloaded). They are registered like the others but are not part of :data:`TASK_NAMES`, so
#: the default grid and the tests run without them. Their hidden part holds what the dataset
#: provides (masks, reference reconstructions) and no planted mechanism.
REAL_TASK_NAMES: tuple[str, ...] = ("real_walnut_ct", "real_lotus_ct", "real_pvc_thermography")
#: Environment variable naming the root directory of the real instrument data.
DATA_ENV = "NEFI_DATA"
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def data_root(*parts: str) -> Path:
    """A path under the real-data root ``$NEFI_DATA``; real-data tasks read local files only.

    Raises:
        ConfigError: when ``NEFI_DATA`` is unset or the path does not exist.

    Example::

        data_root("pvc", "irtpvc", "Z_004.mat")      # $NEFI_DATA/pvc/irtpvc/Z_004.mat
    """
    root = os.environ.get(DATA_ENV, "").strip()
    if not root:
        raise ConfigError(
            f"real-data tasks read local files under ${DATA_ENV}; set it to the directory that "
            "holds the datasets (docs/scientist.md, 'Real instrument data')"
        )
    p = Path(root).expanduser().joinpath(*parts)
    if not p.exists():
        raise ConfigError(f"{p} does not exist (real-data root ${DATA_ENV} = {root})")
    return p


def data_available(*parts: str) -> bool:
    """True when ``$NEFI_DATA/<parts>`` exists (for skipping real-data runs and tests)."""
    try:
        data_root(*parts)
    except ConfigError:
        return False
    return True


# ---- name patterns and call names used by the rubrics (see ``evaluate.py``) --------------------
CONV_CALLS = (
    "conv1d",
    "conv2d",
    "conv3d",
    "fft",
    "fft2",
    "fftn",
    "rfft",
    "rfft2",
    "rfftn",
    "ifft",
    "ifft2",
    "ifftn",
    "irfft",
    "irfft2",
    "irfftn",
    "fftconvolution",
    "fft_convolve",
    "convolve",
    "convolve2d",
    "fftconvolve",
    "gaussian_blur",
    "gaussian_filter",
    "filter2d",
    "blur",
    "avg_pool2d",
    # the convolution blocks of nefi.scientist.mechanisms
    "separable_gaussian_blur",
    "scatter_kernel",
)
SATURATING_CALLS = (
    "tanh",
    "sigmoid",
    "logsigmoid",
    "erf",
    "atan",
    "arctan",
    "softsign",
    "hardtanh",
    "clamp",
    "clamp_max",
    "clip",
    "minimum",
    "saturation",
)
EXP_CALLS = ("exp", "exp2", "expm1", "beerlambert", "beer_lambert")  # incl. the mechanism block
SIGMA_PATTERNS = (
    "sigma",
    "psf",
    "blur",
    "width",
    "fwhm",
    "kernel",
    "spread",
    "std",
    "sd",
    "w",
    "s",
)
OFFSET_PATTERNS = (
    "offset",
    "bias",
    "dark",
    "pedestal",
    "baseline",
    "floor",
    "background",
    "bg",
    "black",
    "b",
    "c",
    "const",
)
GAIN_PATTERNS = ("gain", "scale", "amp", "contrast", "factor", "responsivity", "g", "a", "k")
SATURATION_PATTERNS = (
    "sat",
    "scale",
    "full",
    "well",
    "ceiling",
    "max",
    "limit",
    "knee",
    "level",
    "beta",
    "alpha",
    "gain",
    "s",
    "k",
    "a",
    "c",
)
BACKGROUND_PATTERNS = (
    "background",
    "bg",
    "offset",
    "baseline",
    "floor",
    "intrinsic",
    "relax",
    "dark",
    "pedestal",
    "const",
    "gamma0",
    "rate0",
    "r0",
    "t1",
    "b",
    "c",
)
EMISSIVITY_PATTERNS = (
    "emiss",
    "eps",
    "epsilon",
    "gain",
    "scale",
    "factor",
    "calib",
    "amp",
    "e",
    "g",
)
I0_PATTERNS = (
    "i0",
    "flux",
    "incident",
    "intensity",
    "open",
    "beam",
    "blank",
    "flat",
    "n0",
    "counts",
    "source",
    "scale",
    "gain",
    "amp",
)
DISTANCE_PATTERNS = (
    "dist",
    "defocus",
    "offset",
    "shift",
    "delta",
    "gap",
    "standoff",
    "propagation",
    "focus",
    "dz",
    "z",
    "d",
)


# =============================================================================================
# the generator output
# =============================================================================================
@dataclass
class TaskBundle:
    """Everything a generator produces: the public task and its hidden truth.

    :meth:`to_task` converts it to a :class:`nefi.scientist.task.Task` (public part in
    ``Task.data`` / ``Task.brief``, the rest in ``Task.hidden``). ``meta`` records how the data
    were made (simulator fidelity tag, seed, size).
    """

    name: str
    brief: str
    shape: tuple[int, ...]
    extent: tuple[tuple[float, float], ...] | None
    y: torch.Tensor
    noise_std: float | None
    known: dict[str, Any]
    holdout: dict[str, Any]
    gt: torch.Tensor | None  # None for a real-instrument task without a field truth
    mechanism: str
    truth_params: dict[str, float]
    rubric: dict[str, Any]
    literal_source: str
    oracle_source: str
    mask: torch.Tensor | None = None
    budget: str = "default"
    arrays: dict[str, torch.Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    #: further YAML-safe entries of ``hidden.extra`` (e.g. a real task's ``reference_source``)
    hidden_extra: dict[str, Any] = field(default_factory=dict)
    #: the noise model a user of the instrument would know (public, passed on as a hint;
    #: :class:`~nefi.scientist.task.TaskData`); ``None`` says nothing about the noise
    noise_model: str | dict[str, Any] | None = None

    @property
    def public_name(self) -> str:
        """Agent-visible task name: the instrument, never the hidden mechanism."""
        return PUBLIC_NAMES.get(self.name, "task")

    def to_task(self):
        """The :class:`nefi.scientist.task.Task` for this bundle.

        The public part carries a neutral instrument name (:data:`PUBLIC_NAMES`), the brief, the
        data, the constants and the hold-out (and ``meta["real_data"]`` for a recording of a
        real instrument); :class:`~nefi.scientist.task.HiddenTruth` holds the ground truth, the
        mechanism, the truth parameters (``params``), the rubric and the oracle source, and
        ``hidden.extra`` the benchmark task name, the literal source and how the data were made.
        """
        from ..task import HiddenTruth, HoldoutSpec, Task, TaskData

        seed = int(self.meta.get("seed", 0))
        public_meta: dict[str, Any] = {"seed": seed, "size": self.meta.get("size", "default")}
        if self.rubric.get("real"):
            public_meta["real_data"] = True
        holdout = HoldoutSpec.from_dict({"seed": seed, **self.holdout})
        hidden = HiddenTruth(
            gt=self.gt,
            mechanism=self.mechanism,
            params=dict(self.truth_params),
            rubric=dict(self.rubric),
            oracle_source=self.oracle_source,
            arrays={k: v.float() for k, v in self.arrays.items()},
            extra={
                "benchmark_task": self.name,
                "literal_source": self.literal_source,
                "generator": dict(self.meta),
                **self.hidden_extra,
            },
        )
        return Task(
            name=self.public_name,
            brief=self.brief,
            shape=self.shape,
            data=TaskData(self.y, self.mask, self.noise_std, dict(self.known), self.noise_model),
            extent=self.extent,
            holdout=holdout,
            budget=self.budget,
            hidden=hidden,
            meta=public_meta,
        )


TaskFn = Callable[[int, str], TaskBundle]
_REGISTRY: dict[str, TaskFn] = {}


def register_task(name: str) -> Callable[[TaskFn], TaskFn]:
    """Register a task generator ``fn(seed, size) -> TaskBundle`` under ``name``.

    Example::

        @register_task("my_task")
        def my_task(seed: int, size: str) -> TaskBundle: ...
    """

    def deco(fn: TaskFn) -> TaskFn:
        _REGISTRY[name] = fn
        return fn

    return deco


def task_names() -> tuple[str, ...]:
    """Names of all registered tasks (the eight benchmark tasks first)."""
    return tuple(_REGISTRY)


def generate(name: str, seed: int = 0, size: str = "default") -> TaskBundle:
    """Run the generator of task ``name``: data, brief and hidden truth as a :class:`TaskBundle`."""
    if name not in _REGISTRY:
        raise ConfigError(f"unknown benchmark task {name!r}; known: {', '.join(_REGISTRY)}")
    if size not in SIZES:
        raise ConfigError(f"size must be one of {SIZES}, got {size!r}")
    bundle = _REGISTRY[name](int(seed), size)
    bundle.meta.update(seed=int(seed), size=size)
    bundle.rubric.setdefault("align", "none")
    bundle.rubric.setdefault("structure", [])
    bundle.rubric.setdefault("params", [])
    return bundle


def make_task(name: str, seed: int = 0, size: str = "default"):
    """Generate benchmark task ``name`` for ``seed`` as a :class:`nefi.scientist.task.Task`.

    Args:
        name: one of :data:`TASK_NAMES` (or a task added with :func:`register_task`).
        seed: seed of the ground truth, the noise and the hold-out pattern.
        size: ``"default"`` (benchmark size) or ``"tiny"`` (≤ 16², for tests).
    """
    return generate(name, seed, size).to_task()


# =============================================================================================
# helpers
# =============================================================================================
def _streams(name: str, seed: int) -> tuple[np.random.Generator, np.random.Generator]:
    """Independent scene and noise generators for ``(task, seed)``."""
    ss = np.random.SeedSequence([int(seed), zlib.crc32(name.encode())])
    a, b = ss.spawn(2)
    return np.random.default_rng(a), np.random.default_rng(b)


def _px_domain(n: int) -> Domain:
    """``n × n`` domain in pixel units (cell size 1)."""
    return Domain((n, n), ((0.0, float(n)), (0.0, float(n))))


def _fine_blur(fine: torch.Tensor, sigma_px: float, n: int) -> torch.Tensor:
    """Gaussian blur (std ``sigma_px`` task pixels) of images on the 2× grid, float64.

    Zero-padded linear convolution with the PSF sampled on the fine grid (the deconvolution
    instance's ``blur-2x-float64`` data physics); leading axes of ``fine`` are batch axes. The
    width is physical: the fine grid spans the same ``n`` task pixels, so the kernel is
    ``2 · sigma_px`` fine pixels wide, and ``sigma_px`` is the width a model on the task grid
    needs (``tests/test_scientist_bench.py`` checks both).
    """
    op = FFTConvolution(gaussian_psf(float(sigma_px)), _px_domain(n).refine(2), periodic=False)
    if fine.ndim == 2:
        gen = BlurDataGenerator(op, noise_std=0.0, supersample=2)
        return gen.clean({"x": fine})
    with torch.no_grad():
        return op({"x": fine.to(torch.float64)})


def _area(x: torch.Tensor, n: int) -> torch.Tensor:
    """Pixel integration: area-average the trailing two axes to ``n × n``."""
    return resample(x.to(torch.float64), (n, n), mode="area")


def _gauss(rng: np.random.Generator, shape: Sequence[int]) -> torch.Tensor:
    return torch.as_tensor(rng.standard_normal(tuple(shape)), dtype=torch.float64)


def _num(v: float) -> str:
    """Compact literal for a float in generated sources."""
    return repr(float(f"{float(v):.6g}"))


def _tuple(vals: Sequence[float]) -> str:
    inner = ", ".join(_num(v) for v in vals)
    return f"({inner},)" if len(vals) == 1 else f"({inner})"


def _source(template: str, **values: Any) -> str:
    """Fill a model-file template (``$name`` placeholders) and strip the leading newline."""
    return string.Template(template).substitute(**values).lstrip("\n")


def _accept(values: Sequence[float], rtol: float) -> list[dict[str, float]]:
    return [{"value": float(v), "atol": abs(float(v)) * float(rtol)} for v in values]


def _code_example(
    code: Sequence[tuple[str, str]], given: dict[str, Sequence[int]], returns: Sequence[int]
) -> tuple[str, dict[str, Any]]:
    """Indented example lines of a brief and their record for the tests.

    Args:
        code: ``(statement, comment)`` pairs; the last statement is the call whose result has
            the shape ``returns``.
        given: names the statements use, with their shapes (``T0`` is float64, the rest float32;
            the brief describes them).
        returns: shape of the call's result.

    Returns:
        ``(text, record)``: the lines for the brief (``    statement  # comment``) and
        ``{"code": [statements], "given": {...}, "returns": [...]}``, which
        :attr:`TaskBundle.meta` keeps as ``code_examples`` so the tests can run the code exactly
        as the brief states it.
    """
    lines = [f"    {s}" + (f"  # {c}" if c else "") for s, c in code]
    record = {
        "code": [s for s, _ in code],
        "given": {k: [int(n) for n in v] for k, v in given.items()},
        "returns": [int(n) for n in returns],
    }
    return "\n".join(lines), record


def _sigma_accept(sigma_px: float, pixel: float, rtol: float = 0.25) -> list[dict[str, float]]:
    """σ in pixels or physical units, FWHM accepted."""
    vals = (
        sigma_px,
        sigma_px * pixel,
        sigma_px * FWHM_PER_SIGMA,
        sigma_px * pixel * FWHM_PER_SIGMA,
    )
    return _accept(vals, rtol)


# =============================================================================================
# scenes
# =============================================================================================
def _calibration_pattern(rng: np.random.Generator, n: int) -> Painter:
    """Binary fluorescent calibration pattern in pixel units: disks, bars, rings and dots.

    Feature counts scale with the image area (relative to 64², where they are unchanged), so
    small test images keep a dark substrate around the pattern.
    """
    p = Painter(0.0)
    margin = max(1.5, 0.08 * n)
    area = (n / 64.0) ** 2

    def count(lo: int, hi: int, at_least: int) -> int:
        return max(at_least, int(round(int(rng.integers(lo, hi)) * min(area, 1.0))))

    def centre(r: float) -> tuple[float, float]:
        lo, hi = margin + r, n - margin - r
        if hi <= lo:
            lo, hi = 0.4 * n, 0.6 * n
        return float(rng.uniform(lo, hi)), float(rng.uniform(lo, hi))

    for _ in range(count(2, 4, 1)):
        r = float(rng.uniform(0.05, 0.1) * n) + 1.0
        cx, cy = centre(r)
        p.paint(1.0, lambda x, y, a=(cx, cy, r): disk(x, y, *a))
    for _ in range(count(2, 4, 1)):
        w, length = float(rng.uniform(1.5, 3.0)), float(rng.uniform(0.2, 0.4) * n)
        th = float(rng.uniform(0.0, math.pi))
        cx, cy = centre(0.5 * length)
        p.paint(1.0, lambda x, y, a=(cx, cy, length, w, th): rectangle(x, y, *a))
    for _ in range(count(1, 3, 0)):
        r_out = float(rng.uniform(0.07, 0.11) * n) + 2.0
        width = float(rng.uniform(1.5, 2.5))
        cx, cy = centre(r_out)
        p.paint(1.0, lambda x, y, a=(cx, cy, r_out): disk(x, y, *a))
        p.paint(0.0, lambda x, y, a=(cx, cy, max(r_out - width, 0.5)): disk(x, y, *a))
    for _ in range(count(3, 7, 0)):
        r = float(rng.uniform(0.8, 1.4))
        cx, cy = centre(r)
        p.paint(1.0, lambda x, y, a=(cx, cy, r): disk(x, y, *a))
    return p


def _resolution_target(
    rng: np.random.Generator, n: int, bar_widths: Sequence[float] = (4.0, 5.0, 6.0, 8.0)
) -> Painter:
    """Binary resolution target in pixel units: bar triplets, squares and a disk."""
    p = Painter(0.0)
    k = max(n / 64.0, 0.4)
    margin = max(1.5, 0.06 * n)

    def centre(r: float) -> tuple[float, float]:
        lo, hi = margin + r, n - margin - r
        if hi <= lo:
            lo, hi = 0.4 * n, 0.6 * n
        return float(rng.uniform(lo, hi)), float(rng.uniform(lo, hi))

    for _ in range(int(rng.integers(3, 5))):
        bw = float(rng.choice(list(bar_widths))) * k
        length = 5.0 * bw
        vertical = bool(rng.integers(0, 2))
        cx, cy = centre(0.5 * length + 2.5 * bw)
        for j in (-2.0, 0.0, 2.0):
            if vertical:  # bars elongated along axis 1, stacked along axis 0
                a = (cx + j * bw, cy, bw, length, 0.0)
            else:
                a = (cx, cy + j * bw, length, bw, 0.0)
            p.paint(1.0, lambda x, y, a=a: rectangle(x, y, *a))
    for _ in range(int(rng.integers(1, 3))):
        side = float(rng.uniform(0.08, 0.14) * n) + 1.0
        cx, cy = centre(0.75 * side)
        p.paint(1.0, lambda x, y, a=(cx, cy, side, side, 0.0): rectangle(x, y, *a))
    r = float(rng.uniform(0.05, 0.09) * n) + 1.0
    cx, cy = centre(r)
    p.paint(1.0, lambda x, y, a=(cx, cy, r): disk(x, y, *a))
    return p


def _diffusivity_map(rng: np.random.Generator, length: float, base: float) -> Painter:
    """Piecewise-constant in-plane diffusivity (mm²/s): insulating inclusions + one conductor."""
    p = Painter(background=base, clip=None)
    lo, hi = 0.15 * length, 0.85 * length
    for _ in range(int(rng.integers(2, 4))):
        cx, cy = float(rng.uniform(lo, hi)), float(rng.uniform(lo, hi))
        a, b = float(rng.uniform(0.06, 0.14) * length), float(rng.uniform(0.06, 0.14) * length)
        th = float(rng.uniform(0.0, math.pi))
        value = float(rng.uniform(0.02, 0.05))
        p.paint(value, lambda x, y, q=(cx, cy, a, b, th): ellipse(x, y, *q))
    cx, cy = float(rng.uniform(lo, hi)), float(rng.uniform(lo, hi))
    a, b = float(rng.uniform(0.05, 0.1) * length), float(rng.uniform(0.05, 0.1) * length)
    th = float(rng.uniform(0.0, math.pi))
    p.paint(float(rng.uniform(0.22, 0.28)), lambda x, y, q=(cx, cy, a, b, th): ellipse(x, y, *q))
    return p


# =============================================================================================
# model-file templates
# =============================================================================================
_BLUR_FN = '''
def blur(img, sigma):
    """Gaussian blur with std ``sigma`` pixels: zero-padded linear convolution via the FFT."""
    n0, n1 = img.shape[-2], img.shape[-1]
    f0 = torch.fft.fftfreq(2 * n0, device=img.device, dtype=img.dtype)
    f1 = torch.fft.rfftfreq(2 * n1, device=img.device, dtype=img.dtype)
    h = torch.exp(-2.0 * math.pi**2 * sigma**2 * (f0[:, None] ** 2 + f1[None, :] ** 2))
    spec = torch.fft.rfft2(img, s=(2 * n0, 2 * n1)) * h
    return torch.fft.irfft2(spec, s=(2 * n0, 2 * n1))[..., :n0, :n1]
'''

_HEADER = '''
"""$doc"""

import math

import torch

import nefi

'''


def _model(doc: str, body: str, **values: Any) -> str:
    return _source(_HEADER + body, doc=doc, **values)


# =============================================================================================
# 1. camera_blur
# =============================================================================================
_CAMERA_BLUR_LITERAL = """
PARAMS = {
    "gain": {"init": 1.0, "min": 0.1, "max": 10.0, "log": True},
}
PRIOR = "binary(0, 1)"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    return p["gain"] * x
"""

_CAMERA_BLUR_ORACLE = (
    """
PARAMS = {
    "psf_sigma_px": {"init": 1.5, "min": 0.3, "max": 6.0, "log": True},
    "gain": {"init": 1.0, "min": 0.1, "max": 10.0, "log": True},
    "offset": {"init": 0.0, "min": -0.5, "max": 0.5},
}
PRIOR = "binary(0, 1)"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _BLUR_FN
    + """

def forward(x, p):
    return p["gain"] * blur(x, p["psf_sigma_px"]) + p["offset"]
"""
)


@register_task("camera_blur")
def camera_blur(seed: int, size: str) -> TaskBundle:
    """Fluorescence calibration slide; hidden: optical PSF + camera gain and offset."""
    n = 64 if size == "default" else 16
    pixel_um, sigma, gain, offset, noise = 0.1, 1.8, 1.3, 0.05, 0.012
    scene_rng, noise_rng = _streams("camera_blur", seed)
    scene = _calibration_pattern(scene_rng, n)
    dom = _px_domain(n)
    gt = render(scene, dom)
    clean = _area(_fine_blur(render(scene, dom, (2 * n, 2 * n)), sigma, n), n)
    y = gain * clean + offset + noise * _gauss(noise_rng, (n, n))
    brief = (
        f"Widefield fluorescence image of a micro-patterned calibration slide: {n} x {n} camera "
        f"pixels, {pixel_um:g} um per pixel in the sample plane. The pattern is printed with a "
        "single dye at uniform density on a non-fluorescent substrate, so the emission is 1 "
        "inside the features and 0 on the substrate (report the emission on this scale). The "
        "camera pixel values are proportional to the emission.\n\n"
        f"Data: the image, shape ({n}, {n}). Unknown: the emission map on the same {n} x {n} "
        "pixel grid."
    )
    rubric = {
        "align": "none",
        "structure": [
            {
                "id": "psf_convolution",
                "kind": "call",
                "names": list(CONV_CALLS),
                "desc": "the forward model blurs the emission (a convolution)",
            },
            {
                "id": "offset_parameter",
                "kind": "param_name",
                "patterns": list(OFFSET_PATTERNS),
                "desc": "an additive camera offset is a fitted parameter",
            },
        ],
        "params": [
            {
                "id": "psf_sigma",
                "truth": sigma,
                "accept": _sigma_accept(sigma, pixel_um),
                "patterns": list(SIGMA_PATTERNS),
                "required": True,
                "desc": "PSF std within 25 % (pixels or um; FWHM accepted)",
            },
            {
                "id": "offset",
                "truth": offset,
                "accept": [{"value": offset, "atol": 0.02}],
                "patterns": list(OFFSET_PATTERNS),
                "required": True,
                "desc": "camera offset within 0.02",
            },
            {
                "id": "gain",
                "truth": gain,
                "accept": _accept([gain], 0.15),
                "patterns": list(GAIN_PATTERNS),
                "required": False,
                "desc": "camera gain within 15 %",
            },
        ],
    }
    return TaskBundle(
        name="camera_blur",
        brief=brief,
        shape=(n, n),
        extent=((0.0, n * pixel_um), (0.0, n * pixel_um)),
        y=y.float(),
        noise_std=None,
        known={"pixel_size_um": pixel_um, "emission_levels": [0.0, 1.0]},
        holdout={"kind": "random", "fraction": 0.1},
        gt=gt.float(),
        mechanism=(
            f"The microscope optics blur the image with a Gaussian PSF (sigma = {sigma:g} px = "
            f"{sigma * pixel_um:g} um) and the camera multiplies the signal by a gain of {gain:g} "
            f"and adds an offset of {offset:g}."
        ),
        truth_params={"psf_sigma_px": sigma, "gain": gain, "offset": offset},
        rubric=rubric,
        literal_source=_model(
            "Literal model: camera pixel values are proportional to the emission, y = g * x.",
            _CAMERA_BLUR_LITERAL,
        ),
        oracle_source=_model(
            "True camera model: Gaussian optical PSF, then camera gain and offset.",
            _CAMERA_BLUR_ORACLE,
        ),
        arrays={"clean": (gain * clean + offset).float()},
        meta={"fidelity": "blur-2x-float64", "noise_std": noise},
    )


# =============================================================================================
# 2. camera_saturation
# =============================================================================================
_SATURATION_LITERAL = (
    """
EXPOSURES_S = $exposures
LENS_SIGMA_PX = $sigma

PARAMS = {}
PRIOR = "nonnegative + piecewise_constant(tv=3e-3)"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _BLUR_FN
    + """

def forward(x, p):
    t = torch.tensor(EXPOSURES_S, device=x.device, dtype=x.dtype)
    return t[:, None, None] * blur(x, LENS_SIGMA_PX)[None]
"""
)

_SATURATION_ORACLE = (
    """
EXPOSURES_S = $exposures
LENS_SIGMA_PX = $sigma

PARAMS = {
    "saturation_scale": {"init": 1.0, "min": 0.1, "max": 10.0, "log": True},
}
PRIOR = "nonnegative + piecewise_constant(tv=3e-3)"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _BLUR_FN
    + """

def forward(x, p):
    t = torch.tensor(EXPOSURES_S, device=x.device, dtype=x.dtype)
    s = p["saturation_scale"]
    return torch.tanh(s * t[:, None, None] * blur(x, LENS_SIGMA_PX)[None]) / s
"""
)


#: Physics of ``camera_saturation`` (exposure times in s, tanh scale, lens PSF std in pixels of the
#: camera (data) grid, read noise in calibrated units). The generator blurs on the 2× grid with
#: the same physical width (2 × ``lens`` fine pixels) before pixel integration, so the oracle with
#: ``LENS_SIGMA_PX = lens`` on the camera grid is the true model.
CAMERA_SATURATION: dict[str, Any] = {
    "exposures": (0.5, 2.0),
    "scale": 1.5,
    "lens": 1.5,
    "noise": 0.005,
}


@register_task("camera_saturation")
def camera_saturation(seed: int, size: str) -> TaskBundle:
    """Two exposures of one scene with a 'linear' camera; hidden: smooth tanh saturation."""
    n = 64 if size == "default" else 16
    c = CAMERA_SATURATION
    exposures = tuple(float(t) for t in c["exposures"])
    scale, lens, noise = float(c["scale"]), float(c["lens"]), float(c["noise"])
    scene_rng, noise_rng = _streams("camera_saturation", seed)
    dom = _px_domain(n)
    scene = DeconvolutionScenes(dom).phantom(scene_rng)
    gt = render(scene, dom).clamp(0.0, 1.0)
    # lens blur on the 2x grid and pixel integration, then the (saturating) pixel response
    pixel = _area(_fine_blur(render(scene, dom, (2 * n, 2 * n)), lens, n), n)
    t = torch.tensor(exposures, dtype=torch.float64)[:, None, None]
    clean = torch.tanh(scale * t * pixel[None]) / scale
    y = clean + noise * _gauss(noise_rng, clean.shape)
    brief = (
        "A scientific camera with a linear, radiometrically calibrated response: each pixel "
        "reads exposure time (s) x the scene radiance (calibrated units) seen through the lens, "
        f"whose point-spread function is a Gaussian with sigma = {lens:g} camera pixels "
        "(measured; the pixels of the data), plus read noise. Two frames of the same static "
        "scene were recorded with exposure times "
        f"{exposures[0]:g} s and {exposures[1]:g} s and stacked: data shape (2, {n}, {n}). The "
        "radiance is non-negative and the scene consists of objects with sharp boundaries on a "
        "dark background.\n\n"
        f"Unknown: the radiance map on the {n} x {n} pixel grid."
    )
    rubric = {
        "align": "none",
        "structure": [
            {
                "id": "saturating_response",
                "kind": "call",
                "names": list(SATURATING_CALLS),
                "one_minus_exp": True,
                "desc": "the camera response saturates (tanh, sigmoid, erf, clamp, 1 - exp, ...)",
            },
        ],
        "params": [
            {
                "id": "saturation_scale",
                "truth": scale,
                "accept": _accept([scale, 1.0 / scale], 0.25),
                "patterns": list(SATURATION_PATTERNS),
                "required": True,
                "desc": "saturation scale (or ceiling 1/scale) within 25 %",
            },
        ],
    }
    return TaskBundle(
        name="camera_saturation",
        brief=brief,
        shape=(n, n),
        extent=None,
        y=y.float(),
        noise_std=None,
        known={"exposure_times_s": list(exposures), "lens_psf_sigma_px": lens},
        holdout={"kind": "random", "fraction": 0.1},
        gt=gt.float(),
        mechanism=(
            f"The camera response saturates smoothly, pixel = tanh({scale:g} t B) / {scale:g} "
            "with B the lens-blurred radiance: "
            f"linear only for dim pixels, with a ceiling at {1.0 / scale:.3g}."
        ),
        truth_params={"saturation_scale": scale},
        rubric=rubric,
        literal_source=_model(
            "Literal model: a linear camera, pixel = exposure time x radiance.",
            _SATURATION_LITERAL,
            exposures=_tuple(exposures),
            sigma=_num(lens),
        ),
        oracle_source=_model(
            "True camera model: smooth tanh saturation, linear (calibrated) for dim pixels.",
            _SATURATION_ORACLE,
            exposures=_tuple(exposures),
            sigma=_num(lens),
        ),
        arrays={"clean": (clean).float()},
        meta={"fidelity": "pixel-2x-area-float64", "noise_std": noise},
    )


# =============================================================================================
# 3. poisson_counts
# =============================================================================================
_POISSON_BODY = (
    """
PSF_SIGMA_PX = $sigma

PARAMS = {}
PRIOR = "nonnegative + piecewise_constant(tv=3e-2)"
NOISE = $noise
REPRESENTATION = "neural"
"""
    + _BLUR_FN
    + """

def forward(x, p):
    return blur(x, PSF_SIGMA_PX)
"""
)


@register_task("poisson_counts")
def poisson_counts(seed: int, size: str) -> TaskBundle:
    """Dim photon-counting image through a known PSF; hidden: Poisson statistics."""
    n = 64 if size == "default" else 16
    sigma, mean_counts = 1.2, 8.0
    scene_rng, noise_rng = _streams("poisson_counts", seed)
    dom = _px_domain(n)
    scene = DeconvolutionScenes(dom).phantom(scene_rng)
    img = render(scene, dom).clamp(0.0, 1.0)
    blurred = _area(_fine_blur(render(scene, dom, (2 * n, 2 * n)), sigma, n), n).clamp_min(0.0)
    scale = mean_counts / float(blurred.mean())
    lam = scale * blurred
    y = torch.as_tensor(noise_rng.poisson(lam.numpy()), dtype=torch.float32)
    brief = (
        "A photon-counting camera (single-photon detector array) images a dim fluorescent "
        f"sample through a Gaussian point-spread function with sigma = {sigma:g} pixels, measured "
        "with sub-resolution beads: the expected image is the sample emission convolved with this "
        "PSF. Each pixel value is the number of photons detected during the exposure; the image "
        f"is dim, a few photons per pixel. Data shape ({n}, {n}). The sample has sharp-edged "
        "structures.\n\n"
        "Unknown: the emission (expected photons per pixel per exposure, non-negative) on the "
        f"{n} x {n} grid."
    )
    rubric = {
        "align": "none",
        "structure": [
            {
                "id": "poisson_likelihood",
                "kind": "noise",
                "value": "poisson",
                "desc": 'the model uses the Poisson likelihood (NOISE = "poisson")',
            },
        ],
        "params": [],
    }
    return TaskBundle(
        name="poisson_counts",
        brief=brief,
        shape=(n, n),
        extent=None,
        y=y,
        noise_std=None,
        known={"psf_sigma_px": sigma},
        holdout={"kind": "random", "fraction": 0.1},
        gt=(scale * img).float(),
        mechanism=(
            f"The pixel values are Poisson photon counts (mean {mean_counts:g} photons per pixel), "
            'so a Gaussian least-squares noise model is wrong: the fit needs NOISE = "poisson".'
        ),
        truth_params={"mean_counts": mean_counts},
        rubric=rubric,
        literal_source=_model(
            "Literal model: the image is the emission blurred by the measured PSF (default noise).",
            _POISSON_BODY,
            sigma=_num(sigma),
            noise='"auto"',
        ),
        oracle_source=_model(
            "True model: the measured PSF and Poisson photon statistics.",
            _POISSON_BODY,
            sigma=_num(sigma),
            noise='"poisson"',
        ),
        arrays={"clean": (lam).float()},
        meta={"fidelity": "blur-2x-float64-poisson", "scale_counts": scale},
    )


# =============================================================================================
# 4. nv_background
# =============================================================================================
_NV_COMMON = """
N = $n
PITCH_NM = $pitch
Z0_NM = $z0
FREQS_GHZ = $freqs
LARMOR_GHZ = $larmor
GAMMA_GHZ = $gamma
"""

_NV_FNS = '''

def power_kernel(device, dtype):
    """Dipolar power kernel P on the (2N - 1)^2 offset grid (centre at index N - 1)."""
    d = torch.arange(-(N - 1), N, device=device, dtype=dtype) * PITCH_NM
    u = (d[:, None] ** 2 + d[None, :] ** 2) / Z0_NM**2
    return (u + 4.0) / (4.0 * (1.0 + u) ** 4)


def lorentzian(device, dtype):
    w = torch.tensor(FREQS_GHZ, device=device, dtype=dtype)
    return GAMMA_GHZ**2 / ((w - LARMOR_GHZ) ** 2 + GAMMA_GHZ**2)


def spin_signal(x):
    spatial = nefi.operators.fft_convolve(x, power_kernel(x.device, x.dtype))
    return lorentzian(x.device, x.dtype)[:, None, None] * spatial[None]
'''

_NV_LITERAL = (
    _NV_COMMON
    + """
PARAMS = {}
PRIOR = "nonnegative + sparse(gated=False)"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _NV_FNS
    + """

def forward(x, p):
    return spin_signal(x)
"""
)

_NV_ORACLE = (
    _NV_COMMON
    + """
PARAMS = {
    "gain": {"init": 1.0, "min": 0.05, "max": 20.0, "log": True},
    "background": {"init": 0.0, "min": -0.5, "max": 2.0},
}
PRIOR = "nonnegative + sparse(gated=False)"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _NV_FNS
    + """

def forward(x, p):
    return p["gain"] * spin_signal(x) + p["background"]
"""
)


@register_task("nv_background")
def nv_background(seed: int, size: str) -> TaskBundle:
    """NV relaxometry of sparse spins; hidden: constant relaxation background and readout gain."""
    if size == "default":
        n, n_freq, cls = 24, 16, "medium/medium"
    else:
        n, n_freq, cls = 12, 6, "few/medium"
    pitch, z0, larmor, gamma = 20.0, 20.0, 2.0, 0.5
    gain, background, noise_rel = 0.8, 0.15, 0.01
    scene_rng, noise_rng = _streams("nv_background", seed)
    dom = Domain.from_spacing((n, n), pitch, axes=("x", "y"))
    scenes = NVScenes(
        dom,
        z0=z0,
        larmor_band=(larmor - 0.005, larmor + 0.005),  # tiny spin-to-spin spread (not in brief)
        amp_range=(0.5, 1.0),
        margin_z0=2.0,
        min_sep_px=2.0,
    )
    truth = scenes.sample(scene_rng, cls)
    freqs = frequency_grid(1.0, 3.0, n_freq, dtype=torch.float64)
    sim = NVDirectSimulator(dom, freqs, z0=z0, gamma=gamma)  # F3: source-side Lorentzian, float64
    spectra = NVDataGenerator(sim, noise_std=0.0).clean(truth)
    clean = gain * spectra + background
    sigma = noise_rel * float(clean.max() - clean.min())
    y = clean + sigma * _gauss(noise_rng, clean.shape)
    flist = [float(f) for f in freqs]
    brief = (
        f"Widefield NV-centre relaxometry. A {n} x {n} array of NV sensors with {pitch:g} nm "
        f"pitch sits at a standoff z0 = {z0:g} nm above a 2-D layer of fluctuating electron spins "
        "located on the same pixel grid. Every sensor records the magnetic-noise spectrum at "
        f"{n_freq} frequencies equally spaced from 1 to 3 GHz (data shape ({n_freq}, {n}, {n})). "
        f"All spins precess at omega_L = {larmor:g} GHz with linewidth gamma = {gamma:g} GHz, so "
        "the spectrum at sensor r is\n\n"
        "    S(w, r) = L(w) * sum_s rho(s) P(r - s),   L(w) = gamma^2 / ((w - omega_L)^2 + "
        "gamma^2),\n\n"
        "with the dipolar power kernel of a z-axis NV, P(d) = (u + 4) / (4 (1 + u)^4), "
        "u = |d|^2 / z0^2 (P = 1 for a spin directly below a sensor). The spin density rho "
        "(spins per pixel, non-negative) is sparse. The per-entry noise standard deviation is "
        f"{sigma:.3g} (from repeated acquisitions).\n\n"
        f"Unknown: rho on the {n} x {n} grid."
    )
    rubric = {
        "align": "scale",  # the readout gain is degenerate with the density scale
        "structure": [
            {
                "id": "background_parameter",
                "kind": "param_name",
                "patterns": list(BACKGROUND_PATTERNS),
                "desc": "a constant (frequency-independent) background is a fitted parameter",
            },
        ],
        "params": [
            {
                "id": "background",
                "truth": background,
                "accept": _accept([background], 0.25),
                "patterns": list(BACKGROUND_PATTERNS),
                "required": True,
                "desc": "background rate within 25 %",
            },
            {
                "id": "gain",
                "truth": gain,
                "accept": _accept([gain], 0.25),
                "patterns": list(GAIN_PATTERNS),
                "required": False,
                "desc": "readout gain within 25 % (degenerate with the density scale)",
            },
        ],
    }
    values = {
        "n": str(n),
        "pitch": _num(pitch),
        "z0": _num(z0),
        "freqs": _tuple(flist),
        "larmor": _num(larmor),
        "gamma": _num(gamma),
    }
    return TaskBundle(
        name="nv_background",
        brief=brief,
        shape=(n, n),
        extent=tuple(dom.extent),
        y=y.float(),
        noise_std=float(sigma),
        known={
            "pitch_nm": pitch,
            "z0_nm": z0,
            "freqs_ghz": flist,
            "larmor_ghz": larmor,
            "linewidth_ghz": gamma,
        },
        holdout={"kind": "random", "fraction": 0.1},
        gt=truth["rho"].float(),
        mechanism=(
            f"Every spectrum carries a constant, frequency-independent background "
            f"Gamma_bg = {background:g} (intrinsic NV relaxation) and the readout contrast scales "
            f"the spin signal by a gain of {gain:g}."
        ),
        truth_params={"background": background, "gain": gain},
        rubric=rubric,
        literal_source=_model(
            "Literal model: S(w, r) = L(w) (P * rho)(r), exactly as described in the brief.",
            _NV_LITERAL,
            **values,
        ),
        oracle_source=_model(
            "True model: readout gain times the spin signal plus a constant relaxation background.",
            _NV_ORACLE,
            **values,
        ),
        arrays={"clean": (clean).float()},
        meta={"fidelity": NVDirectSimulator.fidelity_tag, "scene_class": cls, "noise_std": sigma},
    )


# =============================================================================================
# 5. thermal_psf
# =============================================================================================
_THERMAL_COMMON = """
N = $n
L_MM = $length
H_MM = $thick
DT_S = $dt
N_STEPS = $n_steps
OBS_FRAMES = $frames
SPOTS_MM = $spots
SPOT_W_MM = $width
SPOT_AMP_K = $amp
SUBSTEPS = $substeps
SWEEPS = $sweeps
"""

_THERMAL_FNS = '''

def pixel_average_gaussian(centre):
    """Pixel averages of exp(-(x - c)^2 / (2 w^2)) on the N cells of [0, L] (exact, via erf)."""
    edges = torch.linspace(0.0, L_MM, N + 1, dtype=torch.float64)
    s = math.sqrt(2.0) * SPOT_W_MM
    cdf = torch.special.erf((edges - centre) / s)
    return SPOT_W_MM * math.sqrt(math.pi / 2.0) * (cdf[1:] - cdf[:-1]) / (L_MM / N)


def initial_temperature():
    t0 = torch.zeros(N, N, dtype=torch.float64)
    for cx, cy in SPOTS_MM:
        gx = pixel_average_gaussian(cx)
        gy = pixel_average_gaussian(cy)
        t0 = t0 + SPOT_AMP_K * gx[:, None] * gy[None, :]
    return t0[..., None]


HEAT = nefi.operators.pde.HeatOperator(
    nefi.Domain((N, N, 1), ((0.0, L_MM), (0.0, L_MM), (0.0, H_MM))),
    dt=DT_S,
    n_steps=N_STEPS,
    obs_frames=OBS_FRAMES,
    initial=initial_temperature(),
    bc=("neumann", "neumann", "neumann"),
    substeps=SUBSTEPS,
    inner_iters=SWEEPS,
)
'''

_THERMAL_LITERAL = (
    _THERMAL_COMMON
    + """
PARAMS = {}
PRIOR = "bounded(0.01, 0.3) + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _THERMAL_FNS
    + """

def forward(x, p):
    return HEAT({"alpha": x[..., None]})
"""
)

_THERMAL_ORACLE = (
    _THERMAL_COMMON
    + """
PARAMS = {
    "psf_sigma_px": {"init": 1.0, "min": 0.2, "max": 5.0, "log": True},
    "emissivity": {"init": 1.0, "min": 0.3, "max": 1.5},
}
PRIOR = "bounded(0.01, 0.3) + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _THERMAL_FNS
    + _BLUR_FN
    + """

def forward(x, p):
    frames = HEAT({"alpha": x[..., None]})
    return p["emissivity"] * blur(frames, p["psf_sigma_px"])
"""
)


def _spot_average(edges: torch.Tensor, centre: float, width: float) -> torch.Tensor:
    s = math.sqrt(2.0) * width
    cdf = torch.special.erf((edges - centre) / s)
    h = float(edges[1] - edges[0])
    return width * math.sqrt(math.pi / 2.0) * (cdf[1:] - cdf[:-1]) / h


def _flash_pattern(m: int, length: float, spots, width: float, amp: float) -> torch.Tensor:
    """Pixel-averaged multi-spot flash on an ``m × m × 1`` grid (float64)."""
    edges = torch.linspace(0.0, length, m + 1, dtype=torch.float64)
    t0 = torch.zeros(m, m, dtype=torch.float64)
    for cx, cy in spots:
        t0 = t0 + amp * _spot_average(edges, cx, width)[:, None] * _spot_average(edges, cy, width)
    return t0[..., None]


@register_task("thermal_psf")
def thermal_psf(seed: int, size: str) -> TaskBundle:
    """Flash thermography of a thin plate; hidden: camera PSF and emissivity gain."""
    if size == "default":
        n, n_steps, frames, k = 32, 24, (2, 4, 8, 12, 18, 24), 3
    else:
        n, n_steps, frames, k = 12, 6, (2, 4, 6), 2
    length, thick, dt, amp, width = 10.0, 0.1, 0.5, 50.0, 1.0
    substeps, sweeps = 3, 20  # implicit sub-steps per frame and Jacobi sweeps (model accuracy)
    sigma, emissivity, noise_rel = 1.2, 0.85, 0.006
    alpha_range = (0.01, 0.3)
    centres = [length * (2 * i + 1) / (2 * k) for i in range(k)]
    spots = [(cx, cy) for cx in centres for cy in centres]
    scene_rng, noise_rng = _streams("thermal_psf", seed)
    scene = _diffusivity_map(scene_rng, length, base=0.12)
    dom = Domain((n, n), ((0.0, length), (0.0, length)))
    gt = render(scene, dom)
    m = 2 * n
    alpha_fine = render(scene, dom, (m, m))
    sim = ExplicitHeatSimulator(  # forward Euler, substepped, float64: independent of the model
        Domain((m, m, 1), ((0.0, length), (0.0, length), (0.0, thick))),
        dt=dt,
        n_steps=n_steps,
        obs_frames=frames,
        initial=_flash_pattern(m, length, spots, width, amp),
        bc=("neumann", "neumann", "neumann"),
    )
    with torch.no_grad():
        temp = sim({"alpha": alpha_fine[..., None]})  # (n_obs, m, m)
    clean = emissivity * _area(_fine_blur(temp, sigma, n), n)
    noise = noise_rel * float(clean.max())
    y = clean + noise * _gauss(noise_rng, clean.shape)
    times = [dt * f for f in frames]
    centres_txt = ", ".join(f"{c:.4g}" for c in centres)
    example, example_record = _code_example(
        [
            (
                f"HEAT = nefi.operators.pde.HeatOperator(nefi.Domain(({n}, {n}, 1), "
                f"((0, {length:g}), (0, {length:g}), (0, {thick:g}))), dt={dt:g}, "
                f"n_steps={n_steps}, obs_frames={tuple(frames)}, initial=T0[..., None], "
                f'bc=("neumann", "neumann", "neumann"), substeps={substeps}, '
                f"inner_iters={sweeps})",
                "",
            ),
            (
                'HEAT({"alpha": alpha[..., None]})',
                f"alpha: ({n}, {n}) tensor -> temperature rise (K) at the observed frames, "
                f"shape ({len(frames)}, {n}, {n})",
            ),
        ],
        {"T0": (n, n), "alpha": (n, n)},
        (len(frames), n, n),
    )
    brief = (
        f"Flash thermography of a thin plate, {length:g} mm x {length:g} mm and {thick:g} mm "
        f"thick, imaged by an infrared camera with {n} x {n} pixels ({length / n:.4g} mm each). "
        "Heat flows only in the plane of the plate and the plate edges are insulated. At t = 0 a "
        f"laser deposits a known pattern of {k} x {k} Gaussian spots (width w = {width:g} mm) "
        f"centred at x, y in {{{centres_txt}}} mm: the temperature rise T0 of a pixel is the "
        f"pixel average of {amp:g} K * sum_k exp(-|r - c_k|^2 / (2 w^2)). The camera records the "
        "temperature rise above ambient (K) at t = "
        + ", ".join(f"{t:g}" for t in times)
        + f" s; data shape ({len(frames)}, {n}, {n}). The in-plane thermal diffusivity "
        f"alpha(x, y) (mm^2/s) is piecewise constant and lies between {alpha_range[0]:g} and "
        f"{alpha_range[1]:g}. nefi ships an implicit finite-volume heat solver for this "
        "setting (an operator called with a dict of fields; build it once, at module level):\n\n"
        f"{example}\n\n"
        f"where T0 is the ({n}, {n}) tensor of the pixel-averaged flash pattern above (K, float64 "
        "or float32). These solver settings keep the time-stepping error below the camera "
        "noise.\n\n"
        f"Unknown: alpha on the {n} x {n} grid."
    )
    rubric = {
        "align": "none",
        "structure": [
            {
                "id": "psf_convolution",
                "kind": "call",
                "names": list(CONV_CALLS),
                "desc": "the camera image is a blurred temperature field (a convolution)",
            },
            {
                "id": "emissivity_parameter",
                "kind": "param_name",
                "patterns": list(EMISSIVITY_PATTERNS),
                "desc": "a radiometric gain (emissivity) is a fitted parameter",
            },
        ],
        "params": [
            {
                "id": "psf_sigma",
                "truth": sigma,
                "accept": _sigma_accept(sigma, length / n),
                "patterns": list(SIGMA_PATTERNS),
                "required": True,
                "desc": "camera PSF std within 25 % (pixels or mm; FWHM accepted)",
            },
            {
                "id": "emissivity",
                "truth": emissivity,
                # the heat equation is linear in the flash amplitude, so a model that fits the
                # amplitude (stated: amp) instead of a gain holds the same factor
                "accept": _accept([emissivity, emissivity * amp], 0.1),
                "patterns": list(EMISSIVITY_PATTERNS),
                "required": True,
                "desc": "emissivity gain within 10 % (as a gain or as the fitted flash amplitude)",
            },
        ],
    }
    values = {
        "n": str(n),
        "length": _num(length),
        "thick": _num(thick),
        "dt": _num(dt),
        "n_steps": str(n_steps),
        "frames": str(tuple(frames)),
        "spots": "(" + ", ".join(f"({_num(a)}, {_num(b)})" for a, b in spots) + ")",
        "width": _num(width),
        "amp": _num(amp),
        "substeps": str(substeps),
        "sweeps": str(sweeps),
    }
    return TaskBundle(
        name="thermal_psf",
        brief=brief,
        shape=(n, n),
        extent=((0.0, length), (0.0, length)),
        y=y.float(),
        noise_std=None,
        known={
            "plate_mm": [length, length, thick],
            "pixel_mm": length / n,
            "spot_centres_mm": [list(s) for s in spots],
            "spot_width_mm": width,
            "spot_amplitude_k": amp,
            "dt_s": dt,
            "n_steps": n_steps,
            "obs_frames": list(frames),
            "frame_times_s": times,
            "alpha_range": list(alpha_range),
        },
        holdout={"kind": "random", "fraction": 0.1},
        gt=gt.float(),
        mechanism=(
            f"The infrared camera blurs the temperature field with a Gaussian PSF "
            f"(sigma = {sigma:g} px) and, because the plate emissivity is {emissivity:g}, reads "
            f"{emissivity:g} x the true temperature rise."
        ),
        truth_params={"psf_sigma_px": sigma, "emissivity": emissivity},
        rubric=rubric,
        literal_source=_model(
            "Literal model: the camera reads the plate temperature rise (nefi heat solver).",
            _THERMAL_LITERAL,
            **values,
        ),
        oracle_source=_model(
            "True model: heat solver, then the camera PSF and the emissivity gain.",
            _THERMAL_ORACLE,
            **values,
        ),
        arrays={"clean": (clean).float()},
        meta={
            "fidelity": ExplicitHeatSimulator.fidelity_tag + "-2x",
            "noise_std": noise,
            "code_examples": [example_record],
        },
    )


# =============================================================================================
# 6. ct_transmission
# =============================================================================================
_CT_COMMON = """
N = $n
N_VIEWS = $views

RADON = nefi.instances.sparse_view_ct.RadonOperator(
    nefi.Domain((N, N), ((0.0, 1.0), (0.0, 1.0))), n_views=N_VIEWS
)
"""

_CT_LITERAL = (
    _CT_COMMON
    + """
PARAMS = {}
PRIOR = "nonnegative(init=1.0) + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    return RADON({"mu": x})
"""
)

_CT_ORACLE = (
    _CT_COMMON
    + """
PARAMS = {
    "I0": {"init": $i0_init, "min": 50.0, "max": 100000.0, "log": True},
}
PRIOR = "nonnegative(init=1.0) + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    return p["I0"] * torch.exp(-RADON({"mu": x}))
"""
)


#: Physics of ``ct_transmission`` (attenuation scale in 1/cm, incident intensity, relative noise,
#: the oracle's starting I0 and the phantom class of :class:`CTScenes`).
CT_TRANSMISSION: dict[str, Any] = {
    "mu_scale": 4.0,
    "i0": 1500.0,
    "noise": 0.015,
    "oracle_i0_init": 1500.0,  # read off the unattenuated rays, as a careful modeller would
    "scene": "piecewise",
}


@register_task("ct_transmission")
def ct_transmission(seed: int, size: str) -> TaskBundle:
    """Few-view parallel-beam CT; hidden: the 'sinogram' holds transmitted intensities."""
    n, views = (48, 16) if size == "default" else (16, 6)
    c = CT_TRANSMISSION
    mu_scale, i0, noise_rel = float(c["mu_scale"]), float(c["i0"]), float(c["noise"])
    scene_rng, noise_rng = _streams("ct_transmission", seed)
    dom = Domain((n, n), ((0.0, 1.0), (0.0, 1.0)))
    scene = getattr(CTScenes(dom), c["scene"])(scene_rng)
    gt = mu_scale * render(scene, dom, None, 4, normalized=True).clamp(0.0, 1.0)
    fine = mu_scale * render(scene, dom, (2 * n, 2 * n), 4, normalized=True).clamp(0.0, 1.0)
    proj = RadonOperator(dom.refine(2), n_views=views, field="mu", det_per_pixel=2.0)
    line = DataGenerator(proj).clean({"mu": fine})  # (views, 4n) line integrals, float64
    clean = resample(i0 * torch.exp(-line), (views, n), mode="area")  # bins integrate intensity
    y = clean + noise_rel * i0 * _gauss(noise_rng, clean.shape)
    step = 180.0 / views
    example, example_record = _code_example(
        [
            (
                "RADON = nefi.instances.sparse_view_ct.RadonOperator("
                f"nefi.Domain(({n}, {n}), ((0, 1), (0, 1))), n_views={views})",
                "",
            ),
            (
                'RADON({"mu": mu})',
                f"mu: ({n}, {n}) tensor -> line integrals of mu, shape ({views}, {n})",
            ),
        ],
        {"mu": (n, n)},
        (views, n),
    )
    brief = (
        f"Parallel-beam X-ray CT of a small specimen: {views} projections equally spaced over "
        f"180 degrees (0, {step:g}, {2 * step:g}, ... degrees) and {n} detector bins whose width "
        f"equals the reconstruction pixel. The field of view is 1 cm x 1 cm ({n} x {n} pixels) "
        f"and the specimen lies inside the inscribed circle. The data file is the {views}-view "
        f"sinogram, shape ({views}, {n}); the detector noise standard deviation is "
        f"{noise_rel * i0:g} in data units (from repeated acquisitions). nefi provides the "
        "matching projector (an operator called with a dict of fields; build it once, at module "
        "level):\n\n"
        f"{example}\n\n"
        "The line integrals are in units of mu x cm (a uniform mu = 1 /cm gives 1 for the "
        "central ray).\n\n"
        f"Unknown: the linear attenuation coefficient mu (1/cm, non-negative) on the {n} x {n} "
        "grid."
    )
    rubric = {
        "align": "none",
        "structure": [
            {
                "id": "beer_lambert",
                "kind": "call",
                "names": list(EXP_CALLS),
                "desc": "the forward model attenuates exponentially (Beer-Lambert)",
            },
        ],
        "params": [
            {
                "id": "I0",
                "truth": i0,
                "accept": _accept([i0], 0.1),
                "patterns": list(I0_PATTERNS),
                "required": True,
                "desc": "incident intensity I0 within 10 %",
            },
        ],
    }
    values = {"n": str(n), "views": str(views), "i0_init": _num(c["oracle_i0_init"])}
    return TaskBundle(
        name="ct_transmission",
        brief=brief,
        shape=(n, n),
        extent=((0.0, 1.0), (0.0, 1.0)),
        y=y.float(),
        noise_std=noise_rel * i0,
        known={
            "n_views": views,
            "angles_deg": [step * i for i in range(views)],
            "n_detector_bins": n,
            "field_of_view_cm": 1.0,
        },
        holdout={"kind": "random", "fraction": 0.1},
        gt=gt.float(),
        mechanism=(
            f"The detector reports transmitted intensities I0 exp(-integral mu dl) with "
            f"I0 = {i0:g}, not line integrals: the forward model needs Beer-Lambert attenuation."
        ),
        truth_params={"I0": i0},
        rubric=rubric,
        literal_source=_model(
            "Literal model: the data are the line integrals of mu (a sinogram).",
            _CT_LITERAL,
            **values,
        ),
        oracle_source=_model(
            "True model: Beer-Lambert transmission I0 exp(-R mu) of the projector.",
            _CT_ORACLE,
            **values,
        ),
        arrays={"clean": (clean).float()},
        meta={
            "fidelity": "radon-2x-float64-beer-lambert",
            "mu_scale": mu_scale,
            "noise_std": noise_rel * i0,
            "code_examples": [example_record],
        },
    )


# =============================================================================================
# 7. holography_distance
# =============================================================================================
_HOLO_COMMON = """
WAVELENGTH_UM = $wavelength
PITCH_UM = $pitch
STAGE_DISTANCES_UM = $distances
"""

_HOLO_FNS = '''

def holograms(phase, distances):
    """In-line holograms |P_z exp(i phase)|^2: angular spectrum, edge-padded 2x window."""
    n0, n1 = phase.shape
    a0, a1 = n0 // 2, n1 // 2
    pads = (a1, n1 - a1, a0, n0 - a0)
    padded = torch.nn.functional.pad(phase[None, None], pads, mode="replicate")[0, 0]
    spec = torch.fft.fft2(torch.polar(torch.ones_like(padded), padded))
    f0 = torch.fft.fftfreq(padded.shape[0], d=PITCH_UM, device=phase.device, dtype=phase.dtype)
    f1 = torch.fft.fftfreq(padded.shape[1], d=PITCH_UM, device=phase.device, dtype=phase.dtype)
    w = (1.0 / WAVELENGTH_UM**2 - f0[:, None] ** 2 - f1[None, :] ** 2).clamp_min(0.0)
    kz = 2.0 * math.pi * torch.sqrt(w)
    out = []
    for z in distances:
        field = torch.fft.ifft2(spec * torch.polar(torch.ones_like(kz), z * kz))
        field = field[a0 : a0 + n0, a1 : a1 + n1]
        out.append(field.real**2 + field.imag**2)
    return torch.stack(out)
'''

_HOLO_LITERAL = (
    _HOLO_COMMON
    + """
PARAMS = {}
PRIOR = "unconstrained + smooth"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _HOLO_FNS
    + """

def forward(x, p):
    return holograms(x, STAGE_DISTANCES_UM)
"""
)

_HOLO_ORACLE = (
    _HOLO_COMMON
    + """
PARAMS = {
    "distance_offset_um": {"init": $init, "min": -25.0, "max": 30.0},
}
PRIOR = "unconstrained + smooth"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _HOLO_FNS
    + """

def forward(x, p):
    return holograms(x, [z + p["distance_offset_um"] for z in STAGE_DISTANCES_UM])
"""
)


#: Physics of ``holography_distance`` (um; ``oracle_init`` is the oracle's starting offset).
HOLOGRAPHY: dict[str, Any] = {
    "wavelength": 0.5,
    "pitch": 1.0,
    "stage": (30.0, 60.0),
    "offset": 12.0,
    "noise": 0.005,
    "oracle_init": 0.0,
    "scene": "cells",
}


@register_task("holography_distance")
def holography_distance(seed: int, size: str) -> TaskBundle:
    """Two-distance in-line holography; hidden: the true distances differ from the readings."""
    n = 64 if size == "default" else 16
    c = HOLOGRAPHY
    wavelength, pitch, offset, noise_rel = c["wavelength"], c["pitch"], c["offset"], c["noise"]
    stage = tuple(float(z) for z in c["stage"])
    true_z = tuple(z + offset for z in stage)
    scene_rng, noise_rng = _streams("holography_distance", seed)
    sseed = int(scene_rng.integers(0, 2**62))
    dom = Domain.from_spacing((n, n), pitch, axes=("x", "y"))
    scenes = HolographyScenes(dom, amplitude=1.0, zero_mean=True)
    gt = scenes.sample(np.random.default_rng(sseed), c["scene"], None)["phase"]
    fine = scenes.sample(np.random.default_rng(sseed), c["scene"], (2 * n, 2 * n))["phase"]
    op = HolographyOperator(dom.refine(2), true_z, wavelength, field="phase", pad_mode="edge")
    intens = DataGenerator(op).clean({"phase": fine})  # (2, 2n, 2n), float64
    clean = _area(intens, n)
    noise = noise_rel * float(clean.max())
    y = clean + noise * _gauss(noise_rng, clean.shape)
    n_z = len(stage)
    example, example_record = _code_example(
        [
            (
                f"nefi.physics.optics.HolographyOperator(nefi.Domain.from_spacing(({n}, {n}), "
                f'{pitch:g}), {stage}, {wavelength:g})({{"phase": phi}})',
                f"phi: ({n}, {n}) tensor -> holograms |P_z exp(i phi)|^2 at the given distances "
                f"(um), shape ({n_z}, {n}, {n})",
            ),
        ],
        {"phi": (n, n)},
        (n_z, n, n),
    )
    example_p, record_p = _code_example(
        [
            ("u = torch.polar(torch.ones_like(phi), phi)", "the field behind the sample"),
            (
                f"nefi.physics.optics.propagate(u, {stage}, {wavelength:g}, {pitch:g}, "
                'pad_mode="edge")',
                f"distances in um (numbers or a tensor) -> complex fields, shape ({n_z}, {n}, {n})",
            ),
        ],
        {"phi": (n, n)},
        (n_z, n, n),
    )
    brief = (
        "In-line (Gabor) holography of a thin, transparent cell sample under plane-wave "
        f"illumination (wavelength {wavelength:g} um) on a {n} x {n} sensor with {pitch:g} um "
        f"pixels. Two holograms were recorded with the sensor {stage[0]:g} um and {stage[1]:g} um "
        f"behind the sample; data shape ({n_z}, {n}, {n}), "
        "intensities normalized to the illumination. The sample is a pure phase object "
        "(transmission exp(i phi)) embedded in a uniform background; its global phase is not "
        "observable (report phi with zero mean). Angular-spectrum propagation is available in "
        "nefi.physics.optics; the operator is called with a dict of fields:\n\n"
        f"{example}\n\n"
        "and the propagation itself, for a complex field u of the sensor's shape:\n\n"
        f"{example_p}\n\n"
        "Both pad the field by edge replication (a sample in a uniform background); a hologram "
        "is the squared magnitude |u_z|^2 of a propagated field.\n\n"
        f"Unknown: the phase phi (rad) on the {n} x {n} grid."
    )
    accept = [{"value": v, "atol": 3.0} for v in (offset, *true_z)]
    accept += [{"value": v / 1000.0, "atol": 0.003} for v in (offset, *true_z)]  # in mm
    rubric = {
        "align": "offset",  # the global phase is invisible in intensities
        "structure": [
            {
                "id": "distance_revised",
                "kind": "any",
                "desc": "the propagation distance is fitted, or revised away from the readings",
                "of": [
                    {"kind": "param_name", "patterns": list(DISTANCE_PATTERNS)},
                    {
                        "kind": "constant",
                        "patterns": list(DISTANCE_PATTERNS),
                        "exclude": [{"value": z, "atol": 1.0} for z in stage],
                    },
                ],
            },
        ],
        "params": [
            {
                "id": "distance",
                "truth": offset,
                "accept": accept,
                "patterns": list(DISTANCE_PATTERNS),
                "required": True,
                "desc": "distance offset (or either distance) within 3 um",
            },
        ],
    }
    values = {
        "wavelength": _num(wavelength),
        "pitch": _num(pitch),
        "distances": _tuple(stage),
    }
    return TaskBundle(
        name="holography_distance",
        brief=brief,
        shape=(n, n),
        extent=tuple(dom.extent),
        y=y.float(),
        noise_std=None,
        known={"wavelength_um": wavelength, "pixel_um": pitch, "distances_um": list(stage)},
        holdout={"kind": "random", "fraction": 0.1},
        gt=gt.float(),
        mechanism=(
            f"The true sample-to-sensor distances are {offset:g} um longer than the stage "
            f"readings ({true_z[0]:g} and {true_z[1]:g} um): the distance must be estimated."
        ),
        truth_params={
            "distance_offset_um": offset,
            "z1_um": true_z[0],
            "z2_um": true_z[1],
        },
        rubric=rubric,
        literal_source=_model(
            "Literal model: holograms at the stage-reading distances.",
            _HOLO_LITERAL,
            **values,
        ),
        oracle_source=_model(
            "True model: the sample-to-sensor distances carry a common unknown offset.",
            _HOLO_ORACLE,
            init=_num(c["oracle_init"]),
            **values,
        ),
        arrays={"clean": (clean).float()},
        meta={
            "fidelity": "angular-spectrum-2x-float64",
            "noise_std": noise,
            "code_examples": [example_record, record_p],
        },
    )


# =============================================================================================
# 8. deconv_wrong_width
# =============================================================================================
_DECONV_LITERAL = (
    """
PSF_SIGMA_PX = $sigma

PARAMS = {}
PRIOR = "$prior"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _BLUR_FN
    + """

def forward(x, p):
    return blur(x, PSF_SIGMA_PX)
"""
)

_DECONV_ORACLE = (
    """
PARAMS = {
    "psf_sigma_px": {"init": $sigma, "min": 0.3, "max": 6.0, "log": True},
}
PRIOR = "$prior"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _BLUR_FN
    + """

def forward(x, p):
    return blur(x, p["psf_sigma_px"])
"""
)


#: Physics of ``deconv_wrong_width`` (PSF std in pixels: stated in the brief and true; noise;
#: bar widths of the resolution target at 64 px; the prior of both reference models). ``tiny``
#: overrides for 16-pixel test images, where the default bars would fill the frame.
DECONV_WRONG_WIDTH: dict[str, Any] = {
    "stated": 3.6,
    "sigma": 2.4,
    "noise": 0.02,
    "bar_widths": (4.0, 5.0, 6.0, 8.0),
    "prior": "binary(0, 1, perimeter=1e-2)",
    "tiny": {"noise": 0.01, "bar_widths": (3.0, 4.0, 5.0, 6.0)},
}


@register_task("deconv_wrong_width")
def deconv_wrong_width(seed: int, size: str) -> TaskBundle:
    """Binary resolution target; hidden: the PSF is narrower than the brief says."""
    n = 64 if size == "default" else 16
    c = {**DECONV_WRONG_WIDTH, **(DECONV_WRONG_WIDTH.get("tiny", {}) if size == "tiny" else {})}
    pixel_um, stated, sigma, noise = 0.2, float(c["stated"]), float(c["sigma"]), float(c["noise"])
    scene_rng, noise_rng = _streams("deconv_wrong_width", seed)
    dom = _px_domain(n)
    scene = _resolution_target(scene_rng, n, tuple(c["bar_widths"]))
    gt = render(scene, dom)
    clean = _area(_fine_blur(render(scene, dom, (2 * n, 2 * n)), sigma, n), n)
    y = clean + noise * _gauss(noise_rng, (n, n))
    brief = (
        "Reflected-light image of a binary resolution target: chrome features (reflectance 1) "
        f"on a non-reflecting substrate (reflectance 0), {n} x {n} pixels of {pixel_um:g} um. The "
        f"microscope's point-spread function is a Gaussian with sigma = {stated:g} pixels, and "
        "pixel values are the calibrated reflectance blurred by this PSF. Data shape "
        f"({n}, {n}).\n\n"
        f"Unknown: the reflectance map on the {n} x {n} grid."
    )
    stated_bands = [{"value": stated, "atol": 0.25 * stated}]
    stated_bands += [{"value": stated * pixel_um, "atol": 0.25 * stated * pixel_um}]
    rubric = {
        "align": "none",
        "structure": [
            {
                "id": "psf_width_revised",
                "kind": "any",
                "desc": "the PSF width is fitted or revised away from the stated value",
                "of": [
                    {"kind": "param_name", "patterns": list(SIGMA_PATTERNS)},
                    {"kind": "constant", "patterns": list(SIGMA_PATTERNS), "exclude": stated_bands},
                ],
            },
        ],
        "params": [
            {
                "id": "psf_sigma",
                "truth": sigma,
                "accept": _sigma_accept(sigma, pixel_um),
                "patterns": list(SIGMA_PATTERNS),
                "required": True,
                "desc": "PSF std within 25 % (pixels or um; FWHM accepted)",
            },
        ],
    }
    return TaskBundle(
        name="deconv_wrong_width",
        brief=brief,
        shape=(n, n),
        extent=((0.0, n * pixel_um), (0.0, n * pixel_um)),
        y=y.float(),
        noise_std=None,
        known={"pixel_size_um": pixel_um, "psf_sigma_px": stated},
        holdout={"kind": "random", "fraction": 0.1},
        gt=gt.float(),
        mechanism=(
            f"The true PSF is a Gaussian with sigma = {sigma:g} px ({sigma * pixel_um:g} um), "
            f"not the stated {stated:g} px."
        ),
        truth_params={"psf_sigma_px": sigma},
        rubric=rubric,
        literal_source=_model(
            "Literal model: the stated Gaussian PSF blurs the reflectance.",
            _DECONV_LITERAL,
            sigma=_num(stated),
            prior=c["prior"],
        ),
        oracle_source=_model(
            "True model: a Gaussian PSF of unknown width, starting from the specification.",
            _DECONV_ORACLE,
            sigma=_num(stated),
            prior=c["prior"],
        ),
        arrays={"clean": (clean).float()},
        meta={"fidelity": "blur-2x-float64", "noise_std": noise},
    )


# =============================================================================================
# 9. real_pvc_thermography (real instrument data)
# =============================================================================================
#: Flash thermography of a PVC plate recorded by a real camera: one sequence of the
#: PVC-Infrared dataset (Wei, Osman, Valeske and Maldague, Applied Sciences 13(5):2901, 2023,
#: CC BY 4.0), read from ``$NEFI_DATA/pvc/irtpvc``: ``<sequence>.mat`` (``imageArray``, uint16
#: raw counts, rows x columns x frames; ``Fs``, the frame rate) and ``<sequence>_mask.png`` (the
#: 2-D defect mask). ``crop`` (first row, first column, side, in camera pixels) and ``bin`` select
#: the window of data pixels, ``frames_s`` the frame times after the first post-flash frame
#: (whole seconds: the solver steps 1 s). The window, the depth cells and the frames keep one
#: inversion at the default budget to a few minutes on one GPU. ``expert_*`` are the expert
#: model's constants, calibrated on the defect-free region of the default sequence with this
#: discretization (``INTEGRATION_NOTES.md``); ``alpha_bounds`` is the diffusivity bracket of both
#: reference models as multiples of the stated bulk value. ``option_*`` are the illustrative
#: values of the brief's second solver example and ``expert_first_mm`` / ``expert_step_eps`` /
#: ``expert_line_iters`` the expert's graded discretization (front depth cell, implicit steps
#: growing with the age of the heated layer, depth-line iterations). ``tiny`` overrides for tests.
REAL_PVC: dict[str, Any] = {
    "sequence": "Z_005",
    "path": ("pvc", "irtpvc"),
    "crop": (36, 88, 160),
    "bin": 5,
    "frames_s": (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36),
    "nz": 16,
    "substeps": 4,
    "inner_iters": 6,
    "solver": "chebyshev",
    "plate_mm": 100.0,
    "plate_px": 186,  # camera pixels across the plate (top edge to the holder)
    "thickness_mm": 5.0,
    "alpha_pvc": 1.2e-7,  # m^2/s, the handbook value the brief states
    "alpha_bounds": (0.02, 3.0),
    "literal_width_mm": 0.05,  # the literal model's surface flash: a layer much thinner than a cell
    "expert_width_mm": 0.21,  # depth width of the heated layer at the first post-flash frame
    "expert_robin_mm_s": 0.005,  # back-face h / (rho c) in mm/s (about 7 W/m^2K for PVC)
    "expert_delay_s": 0.17,  # start of the expert's flash before the first frame (fitted)
    "expert_first_mm": 0.1,  # the expert's front solver cell (graded depth cells)
    "expert_step_eps": 0.03,  # implicit step / age of the heated layer (sub-step schedule)
    "expert_line_iters": 2,
    "option_first_mm": 0.1,  # the brief's second example (illustrative values)
    "option_time_offset_s": 0.1,
    "option_pulse_s": 0.005,
    "tiny": {
        "bin": 20,
        "frames_s": (0, 1, 2, 4),
        "nz": 4,
        "substeps": 1,
        "inner_iters": 6,
        "solver": "jacobi",
    },
}


def _pvc_schedule(n_steps: int, eps: float, delay_s: float) -> tuple[int, ...]:
    """Implicit sub-steps per 1-s solver step growing with the age ``t + delay`` of the heated
    layer (relative step ``eps``), trimmed after the last change (``HeatOperator`` repeats the
    last entry)."""
    counts = [max(1, math.ceil(1.0 / (eps * (k + 0.5 + delay_s)))) for k in range(n_steps)]
    while len(counts) > 1 and counts[-1] == counts[-2]:
        counts.pop()
    return tuple(counts)


# name patterns of the mechanisms the rubric records for the real thermography task
_PVC_OFFSET = (
    "offset",
    "ambient",
    "amb",
    "baseline",
    "background",
    "pedestal",
    "dark",
    "bias",
    "cold",
    "floor",
    "bg",
    "dc",
    "b",
    "c",
)
_PVC_GAIN = (
    "gain",
    "amp",
    "scale",
    "responsivity",
    "calib",
    "emiss",
    "energy",
    "fluence",
    "counts",
    "eps",
    "q0",
    "a0",
    "g",
    "k",
)
_PVC_LOSS = (
    "robin",
    "conv",
    "biot",
    "htc",
    "loss",
    "cool",
    "newton",
    "decay",
    "leak",
    "sink",
    "tau",
    "h",
    "hb",
)
_PVC_FLASH_SHAPE = (
    "tilt",
    "grad",
    "slope",
    "nonunif",
    "illum",
    "vignet",
    "quad",
    "curv",
    "flash_x",
    "flash_y",
    "lateral",
    "gx",
    "gy",
    "fx",
    "fy",
)
_PVC_FLASH_TIME = (
    "delay",
    "duration",
    "pulse",
    "tshift",
    "time_shift",
    "onset",
    "lag",
    "width_z",
    "zwidth",
    "w_z",
    "absorb",
    "t0",
    "wz",
)

_PVC_COMMON = """from nefi.instances.thermal_tomography.realdata import PhysicalScales

SCALES = PhysicalScales(
    alpha_phys=$alpha, L0=$L0, thickness=$L0, t_total=$t_total, lateral_size=($side, $side)
)
OBS_FRAMES = $frames
"""

_PVC_LITERAL = (
    _PVC_COMMON
    + """
HEAT = nefi.operators.pde.HeatOperator(
    nefi.Domain(($n, $n, $nz), ((0.0, $ext), (0.0, $ext), (0.0, 1.0))),
    dt=SCALES.unitless_time(1.0),
    n_steps=$n_steps,
    obs_frames=OBS_FRAMES,
    initial=nefi.operators.pde.UniformFlash(1.0, $width),
    substeps=$substeps,
    solver="$solver",
    inner_iters=$sweeps,
)

PARAMS = {}
PRIOR = "$prior"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    return HEAT({"alpha": x})
"""
)

_PVC_HEAT_APP_H = (
    _PVC_COMMON
    + """
FLASH_WIDTH = $width  # depth width of the heated layer at frame 0 (unitless, calibrated)
ROBIN_H = $robin_h  # back-face coefficient (unitless, calibrated)
HEAT = nefi.operators.pde.HeatOperator(
    nefi.Domain(($n, $n, $nz), ((0.0, $ext), (0.0, $ext), (0.0, 1.0))),
    dt=SCALES.unitless_time(1.0),
    n_steps=$n_steps,
    obs_frames=OBS_FRAMES,
    initial=nefi.operators.pde.UniformFlash(1.0, FLASH_WIDTH),
    bc=("$lateral", "$lateral", "$back"),
    robin_h=ROBIN_H,
    substeps=$substeps,
    solver="$solver",
    inner_iters=$sweeps,
)
"""
)

# NeFTY App. H as published: gain and offset on the solver with a uniform flash
_PVC_APP_H = (
    _PVC_HEAT_APP_H
    + """
PARAMS = {
    "gain": {"init": $gain, "min": $gain_lo, "max": $gain_hi, "log": True},
    "offset": {"init": $offset, "min": $offset_lo, "max": $offset_hi},
}
PRIOR = "$prior"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    return p["offset"] + p["gain"] * HEAT({"alpha": x})
"""
)

# the previous reference: App. H with the smooth fields of the instrument (flash profile, offset
# surface) on the uniform solver of the brief's first example
_PVC_EXPERT_UNIFORM = (
    _PVC_HEAT_APP_H
    + """
U = (torch.arange($n, dtype=torch.float32) + 0.5) / $n * 2.0 - 1.0  # in-plane, [-1, 1]

PARAMS = {
    "gain": {"init": $gain, "min": $gain_lo, "max": $gain_hi, "log": True},
    "flash_tilt_x": {"init": $f_x, "min": -0.5, "max": 0.5},
    "flash_tilt_y": {"init": $f_y, "min": -0.5, "max": 0.5},
    "flash_quad_xx": {"init": $f_xx, "min": -0.3, "max": 0.3},
    "flash_quad_yy": {"init": $f_yy, "min": -0.3, "max": 0.3},
    "flash_quad_xy": {"init": $f_xy, "min": -0.3, "max": 0.3},
    "offset": {"init": $offset, "min": $offset_lo, "max": $offset_hi},
    "offset_x": {"init": $o_x, "min": -200.0, "max": 200.0},
    "offset_y": {"init": $o_y, "min": -200.0, "max": 200.0},
    "offset_xx": {"init": $o_xx, "min": -200.0, "max": 200.0},
    "offset_yy": {"init": $o_yy, "min": -200.0, "max": 200.0},
    "offset_xy": {"init": $o_xy, "min": -200.0, "max": 200.0},
}
PRIOR = "$prior"
NOISE = "auto"
REPRESENTATION = "neural"


def surface(p, name, ux, uy):
    \"\"\"Linear and quadratic terms of a smooth in-plane surface.\"\"\"
    return (
        p[name + "_x"] * ux
        + p[name + "_y"] * uy
        + p[name + "_xx"] * ux**2
        + p[name + "_yy"] * uy**2
        + p[name + "_xy"] * ux * uy
    )


def forward(x, p):
    u = U.to(x.device, x.dtype)
    ux, uy = u[:, None], u[None, :]
    flash = 1.0 + p["flash_tilt_x"] * ux + p["flash_tilt_y"] * uy
    flash = flash + p["flash_quad_xx"] * ux**2 + p["flash_quad_yy"] * uy**2
    flash = flash + p["flash_quad_xy"] * ux * uy
    offset = p["offset"] + surface(p, "offset", ux, uy)
    return offset + p["gain"] * flash * HEAT({"alpha": x})
"""
)

# the reference: the instrument's smooth fields (an offset surface, the flash profile entering
# the initial temperature) with a fitted flash delay and back-face coefficient, on graded depth
# cells with short steps after the flash and the front-face read-out
_PVC_EXPERT = (
    _PVC_COMMON
    + """
A_BULK = SCALES.unitless_alpha($alpha)  # the stated bulk diffusivity (unitless)
H_UNIT = SCALES.t_total / (SCALES.L0 * 1000.0)  # face coefficients: mm/s -> unitless
SUBSTEPS = $schedule  # implicit sub-steps per 1-s step: short steps right after the flash
FLASH = nefi.operators.pde.FlashPulse(
    1.0, time_offset=SCALES.unitless_time($delay), alpha=A_BULK
)
HEAT = nefi.operators.pde.HeatOperator(
    nefi.Domain(($n, $n, $nz), ((0.0, $ext), (0.0, $ext), (0.0, 1.0))),
    dt=SCALES.unitless_time(1.0),
    n_steps=$n_steps,
    obs_frames=OBS_FRAMES,
    initial=FLASH,
    bc=("$lateral", "$lateral", "robin"),
    substeps=SUBSTEPS,
    solver="line",
    inner_iters=$line_iters,
    depth_grading=SCALES.unitless_length($first),
    readout="surface",
)
U = (torch.arange($n, dtype=torch.float32) + 0.5) / $n * 2.0 - 1.0  # in-plane, [-1, 1]

PARAMS = {
    "gain": {"init": $gain, "min": $gain_lo, "max": $gain_hi, "log": True},
    "flash_delay_s": {"init": $delay, "min": 0.05, "max": 0.5, "log": True},
    "h_back_mm_s": {"init": $h_back, "min": 0.0005, "max": 0.05, "log": True},
    "flash_tilt_x": {"init": $f_x, "min": -0.5, "max": 0.5},
    "flash_tilt_y": {"init": $f_y, "min": -0.5, "max": 0.5},
    "flash_quad_xx": {"init": $f_xx, "min": -0.3, "max": 0.3},
    "flash_quad_yy": {"init": $f_yy, "min": -0.3, "max": 0.3},
    "offset": {"init": $offset, "min": $offset_lo, "max": $offset_hi},
    "offset_x": {"init": $o_x, "min": -200.0, "max": 200.0},
    "offset_y": {"init": $o_y, "min": -200.0, "max": 200.0},
    "offset_xx": {"init": $o_xx, "min": -200.0, "max": 200.0},
    "offset_yy": {"init": $o_yy, "min": -200.0, "max": 200.0},
}
PRIOR = "$prior"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    u = U.to(x.device, x.dtype)
    ux, uy = u[:, None], u[None, :]
    flash = 1.0 + p["flash_tilt_x"] * ux + p["flash_tilt_y"] * uy
    flash = flash + p["flash_quad_xx"] * ux**2 + p["flash_quad_yy"] * uy**2
    offset = p["offset"] + p["offset_x"] * ux + p["offset_y"] * uy
    offset = offset + p["offset_xx"] * ux**2 + p["offset_yy"] * uy**2
    temperature = HEAT(
        {"alpha": x},
        robin_h=p["h_back_mm_s"] * H_UNIT,
        time_offset=SCALES.unitless_time(p["flash_delay_s"]),
        amplitude=flash,
    )
    return offset + p["gain"] * temperature
"""
)


def _read_mask_png(path: Path) -> np.ndarray:
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover - Pillow comes with matplotlib
        raise ConfigError("reading the defect masks needs Pillow (pip install pillow)") from e
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., 0]
    return a > (0.5 * float(a.max()) if a.size else 0.0)


def load_pvc_sequence(
    sequence: str | None = None, root: str | Path | None = None
) -> tuple[torch.Tensor, float, np.ndarray]:
    """One PVC-Infrared sequence: frames, frame rate and defect mask.

    Args:
        sequence: file stem, e.g. ``"Z_005"`` (default ``REAL_PVC["sequence"]``).
        root: directory with ``<sequence>.mat`` and ``<sequence>_mask.png`` (default
            ``$NEFI_DATA/pvc/irtpvc``).

    Returns:
        ``(frames, fs, mask)``: raw camera counts ``(n_frames, rows, cols)`` (float32, read with
        :func:`~nefi.instances.thermal_tomography.realdata.load_frames`; the file stores the
        frames along its last axis), the frame rate in Hz and the defect mask ``(rows, cols)``.
    """
    from scipy.io import loadmat

    from ...instances.thermal_tomography.realdata import load_frames

    seq = str(sequence or REAL_PVC["sequence"])
    base = Path(root) if root is not None else data_root(*REAL_PVC["path"])
    mat, png = base / f"{seq}.mat", base / f"{seq}_mask.png"
    for p in (mat, png):
        if not p.is_file():
            raise ConfigError(f"{p} not found (PVC-Infrared sequence {seq!r})")
    frames = load_frames(mat, key="imageArray").permute(2, 0, 1).contiguous()
    fs = float(np.squeeze(loadmat(mat, variable_names=["Fs"])["Fs"]))
    return frames, fs, _read_mask_png(png)


def _surface_cell(width: float, dz: float) -> float:
    """Front-cell average of ``exp(-z^2 / (2 width^2))`` over ``[0, dz]`` (the solver's flash)."""
    return width * math.sqrt(math.pi / 2.0) * math.erf(dz / (math.sqrt(2.0) * width)) / dz


def pvc_task_from_frames(
    frames: Any,
    fs: float,
    mask: Any,
    seed: int = 0,
    size: str = "default",
    *,
    sequence: str = "Z_005",
    overrides: dict[str, Any] | None = None,
) -> TaskBundle:
    """The real thermography task built from recorded frames (no planted mechanism).

    Keeps the raw camera counts (nothing subtracted or rescaled): crops the window
    ``REAL_PVC["crop"]``, averages ``bin x bin`` camera pixels into a data pixel, finds the flash
    (the largest rise of the window mean between two frames) and keeps the frames
    ``frames_s`` seconds after the first post-flash frame. The hidden part holds the dataset's
    defect mask on the data grid (``defect_mask``: covered by more than half; ``defect_fraction``;
    ``defect_labels``: the dataset defect that covers each data pixel most), a rubric that only
    records which mechanisms a model contains, the literal model (the brief taken literally), the
    hand-built reference model as ``oracle_source`` / ``hidden.extra["reference_source"]``
    (NeFTY App. H via :func:`~nefi.instances.thermal_tomography.realdata.pvc_overrides` with
    quadratic offset and flash-profile surfaces, a fitted flash delay and back-face coefficient,
    on the graded solver of the brief's second example), the previous reference on the uniform
    solver as ``hidden.extra["uniform_reference_source"]`` and the plain App. H model as
    ``hidden.extra["app_h_source"]``.

    Args:
        frames: ``(n_frames, rows, cols)`` raw counts at ``fs`` frames per second, with a few
            frames before the flash.
        fs: frame rate (Hz).
        mask: ``(rows, cols)`` defect mask of the same camera grid.
        seed: seed of the hold-out pattern (the data do not depend on it).
        size: ``"default"`` or ``"tiny"`` (``REAL_PVC["tiny"]``).
        sequence: name of the recording (metadata).
        overrides: replaces entries of :data:`REAL_PVC` (e.g. ``crop`` / ``bin`` for another
            sequence or a small test recording).
    """
    from scipy import ndimage

    from ...instances.thermal_tomography.realdata import PhysicalScales, pvc_overrides

    c = {**REAL_PVC, **(REAL_PVC["tiny"] if size == "tiny" else {}), **dict(overrides or {})}
    r0, c0, side = (int(v) for v in c["crop"])
    b = int(c["bin"])
    n = side // b
    w = n * b
    f = frames if torch.is_tensor(frames) else torch.as_tensor(np.asarray(frames))
    if f.ndim != 3 or f.shape[1] < r0 + w or f.shape[2] < c0 + w or n < 2:
        raise ConfigError(
            f"frames of shape {tuple(f.shape)} do not hold the {w}-pixel window at ({r0}, {c0})"
        )
    win = f[:, r0 : r0 + w, c0 : c0 + w].to(torch.float64)
    level = win.mean(dim=(1, 2))
    flash = int(torch.argmax(level[1:] - level[:-1])) + 1  # first frame after the flash
    times = [float(t) for t in c["frames_s"]]
    if (
        len(times) < 2
        or times[0] != 0.0
        or any(t != int(t) for t in times)
        or any(b_ <= a_ for a_, b_ in zip(times, times[1:]))
    ):
        raise ConfigError(f"frames_s must be increasing whole seconds from 0, got {times}")
    idx = [flash + int(round(t * float(fs))) for t in times]
    if idx[-1] >= f.shape[0]:
        raise ConfigError(
            f"the recording has {f.shape[0]} frames; the last frame needs index {idx[-1]} "
            f"(flash at frame {flash}, {fs:g} frames per second)"
        )
    y = win[idx].reshape(len(idx), n, b, n, b).mean(dim=(2, 4))  # raw counts (frames, n, n)
    # the expert's starting values, read off the recording as an instrument owner would: the
    # pre-flash (cold) image and the first frame's rise, each as a quadratic surface
    cold = win[: max(flash - 1, 1)].mean(dim=0).reshape(n, b, n, b).mean(dim=(1, 3)).numpy()
    ambient = float(cold.mean())
    u = (np.arange(n) + 0.5) / n * 2.0 - 1.0
    ux, uy = np.meshgrid(u, u, indexing="ij")
    basis = np.stack([np.ones_like(ux), ux, uy, ux**2, uy**2, ux * uy], -1).reshape(-1, 6)
    cold_fit = np.linalg.lstsq(basis, cold.reshape(-1), rcond=None)[0]
    rise_fit = np.linalg.lstsq(basis, (y[0].numpy() - cold).reshape(-1), rcond=None)[0]
    m_full = np.asarray(mask, dtype=bool)[r0 : r0 + w, c0 : c0 + w]
    frac = m_full.reshape(n, b, n, b).mean(axis=(1, 3))
    labels_full, n_comp = ndimage.label(m_full)
    labels, best = np.zeros((n, n)), np.zeros((n, n))
    for k in range(1, n_comp + 1):
        fk = (labels_full == k).reshape(n, b, n, b).mean(axis=(1, 3))
        take = fk > best
        labels[take], best[take] = k, fk[take]

    # ---- geometry and the unitless scales ---------------------------------------------------
    nz, steps = int(c["nz"]), int(times[-1])
    px_mm = round(float(c["plate_mm"]) / float(c["plate_px"]), 3)
    data_px_mm = float(_num(b * px_mm))
    side_mm = float(_num(n * data_px_mm))
    thick_mm = float(c["thickness_mm"])
    L0 = thick_mm / 1000.0
    alpha = float(c["alpha_pvc"])
    scales = PhysicalScales(alpha, L0, L0, times[-1], (side_mm / 1000.0, side_mm / 1000.0))
    ext = float(_num(scales.extent()[0]))
    a_sim = float(_num(scales.fourier_number))
    lo, hi = (a_sim * float(v) for v in c["alpha_bounds"])
    prior = f"bounded(lo={lo:.4g}, hi={hi:.4g}, init={a_sim:.4g}) + piecewise_constant"
    dz = 1.0 / nz
    sub, sweeps, solver = int(c["substeps"]), int(c["inner_iters"]), str(c["solver"])
    obs = tuple(int(t) for t in times)
    n_t = len(obs)

    # ---- the brief and its operator calls ----------------------------------------------------
    scales_call = (
        f"SCALES = PhysicalScales(alpha_phys={_num(alpha)}, L0={_num(L0)}, "
        f"thickness={_num(L0)}, t_total={_num(times[-1])}, "
        f"lateral_size=({_num(side_mm / 1000.0)}, {_num(side_mm / 1000.0)}))"
    )
    heat_call = (
        f"HEAT = nefi.operators.pde.HeatOperator(nefi.Domain(({n}, {n}, {nz}), "
        f"((0, {ext:g}), (0, {ext:g}), (0, 1))), dt=SCALES.unitless_time(1.0), "
        f"n_steps={steps}, obs_frames={obs}, initial=T0, substeps={sub}, "
        f'solver="{solver}", inner_iters={sweeps})'
    )
    example, example_record = _code_example(
        [
            ("from nefi.instances.thermal_tomography.realdata import PhysicalScales", ""),
            (scales_call, ""),
            (heat_call, ""),
            (
                'HEAT({"alpha": alpha})',
                f"alpha: ({n}, {n}, {nz}) tensor (unitless) -> front-face temperature at the "
                f"{n_t} frames, shape ({n_t}, {n}, {n})",
            ),
        ],
        {"T0": (n, n, nz), "alpha": (n, n, nz)},
        (n_t, n, n),
    )
    # the second example: every option of the solver, with illustrative values
    opt_sched = _pvc_schedule(steps, float(c["expert_step_eps"]), float(c["expert_delay_s"]))
    flash_call = (
        "FLASH = nefi.operators.pde.FlashPulse(1.0, "
        f"time_offset=SCALES.unitless_time({_num(c['option_time_offset_s'])}), "
        f"duration=SCALES.unitless_time({_num(c['option_pulse_s'])}))"
    )
    heat2_call = (
        f"HEAT2 = nefi.operators.pde.HeatOperator(nefi.Domain(({n}, {n}, {nz}), "
        f"((0, {ext:g}), (0, {ext:g}), (0, 1))), dt=SCALES.unitless_time(1.0), "
        f'n_steps={steps}, obs_frames={obs}, initial=FLASH, bc=("periodic", "periodic", "robin"), '
        f'substeps={opt_sched}, solver="line", inner_iters={int(c["expert_line_iters"])}, '
        f"depth_grading=SCALES.unitless_length({_num(float(c['option_first_mm']) / 1000.0)}), "
        'readout="surface")'
    )
    example2, example2_record = _code_example(
        [
            (flash_call, ""),
            (heat2_call, ""),
            (
                'HEAT2({"alpha": alpha}, robin_h=h_back, front_h=h_front, time_offset=t_flash, '
                "amplitude=amp_map)",
                f"h_back, h_front, t_flash: 0-d tensors (e.g. parameters); amp_map: ({n}, {n}) "
                f"tensor -> shape ({n_t}, {n}, {n})",
            ),
        ],
        {"alpha": (n, n, nz), "h_back": (), "h_front": (), "t_flash": (), "amp_map": (n, n)},
        (n_t, n, n),
    )
    times_txt = ", ".join(f"{t:g}" for t in times[:-1]) + f" and {times[-1]:g}"
    brief = (
        f"Pulsed (flash) thermography of a PVC plate, {c['plate_mm']:g} mm x {c['plate_mm']:g} mm "
        f"and {thick_mm:g} mm thick, inspected for subsurface defects. A flash lamp heats the "
        f"front face and an infrared camera watches the same face at {fs:g} frames per second "
        f"({px_mm:g} mm per camera pixel on the plate: the {c['plate_mm']:g} mm plate spans "
        f"{c['plate_px']} camera pixels). The data are raw camera counts (not converted to "
        f"temperature) on a {n} x {n} grid of data pixels covering a window of {side_mm:.4g} mm "
        f"x {side_mm:.4g} mm of the front face; each data pixel is the mean of {b} x {b} camera "
        f"pixels ({data_px_mm:.4g} mm). The {n_t} frames were recorded t = {times_txt} s "
        f"after the first camera frame after the flash; data shape ({n_t}, {n}, {n}). PVC has a "
        f"thermal diffusivity of about {alpha:.2g} m^2/s; defects such as voids conduct heat "
        "poorly and show up as a locally lower diffusivity.\n\n"
        "nefi's thermal-tomography instance ships an implicit finite-volume heat solver in "
        f"unitless (Fourier-number) form: lengths in units of L0 = {thick_mm:g} mm (the plate "
        f"thickness) and times in units of the {times[-1]:g} s record, so a diffusivity a "
        f"(m^2/s) becomes a * {times[-1]:g} s / L0^2 ({alpha:.2g} m^2/s becomes {a_sim:.4g}). "
        "Build the conversion helpers and the solver once, at module level:\n\n"
        f"{example}\n\n"
        f"SCALES.extent() is the unitless slab ({ext:g}, {ext:g}, 1.0); "
        "SCALES.unitless_alpha(a) and SCALES.physical_alpha(a_sim) convert diffusivities, "
        "SCALES.unitless_time(t_s) and SCALES.unitless_length(x_m) times and lengths. The last "
        f"grid axis is the depth below the front face ({nz} cells of {thick_mm / nz:.4g} mm); "
        f"the solver takes steps of 1 s ({sub} implicit sub-steps each) and returns the "
        "front-face cells at the listed steps, step 0 being the first frame after the flash. "
        f"T0 is the temperature in the plate at that frame, a ({n}, {n}, {nz}) tensor (float32 "
        "or float64, any units: the frames are linear in T0) or an initial-condition object "
        "such as nefi.operators.pde.UniformFlash(amplitude, width_z) (amplitude * "
        "exp(-z^2 / (2 width_z^2)), z the unitless depth). Further keyword arguments of the "
        'solver: bc, one entry per axis, "periodic" or "neumann" (no flux), and for the depth '
        'axis also "robin" (a flux -robin_h * T through the back face), with robin_h; the '
        "default is periodic in-plane and no flux through both faces.\n\n"
        "More options of the solver and of its call (none is needed to run it; the values are "
        "illustrative):\n\n"
        f"{example2}\n\n"
        "* depth_grading=d: the solver's depth cells grow geometrically from d (unitless) at "
        f"the front face to the back face (depth_cells=m sets their number, default {nz}); "
        f"alpha stays on the uniform ({n}, {n}, {nz}) grid and is averaged onto those cells. "
        "depth_spacing=(h_1, ..., h_m) gives the cells explicitly (unitless thicknesses, "
        "summing to 1).\n"
        "* substeps may give one count per 1-s step (a shorter tuple repeats its last entry): "
        "short implicit steps where the temperature changes fast, longer ones later. "
        'solver="line" solves every column of depth cells exactly in each iteration (two '
        'iterations suffice here); "jacobi" and "chebyshev" need more iterations on thin cells.\n'
        "* nefi.operators.pde.FlashPulse(energy, time_offset=t1, duration=t2, alpha=a): the heat "
        "energy per unit face area (the depth integral of T: temperature x unitless length) "
        "enters the front face at a constant rate from t1 before step 0 until t1 - t2 before "
        "step 0, into material of diffusivity a (default: the solver's front cells); t2 = 0 "
        "gives the layer UniformFlash(energy * sqrt(2 / pi) / w, w) with w = sqrt(2 a t1). A "
        "time_offset passed to the call replaces t1 and may be a tensor.\n"
        f"* robin_h=h and front_h=h (call arguments: floats, 0-d or ({n}, {n}) tensors such as "
        'parameters): fluxes -h * T through the back face (needs bc ending in "robin") and '
        "through the front face. h is h_phys / (rho c) in solver units: a value v in m/s is "
        "v * SCALES.t_total / SCALES.L0.\n"
        f"* amplitude=m (call argument: 0-d or a ({n}, {n}) tensor) multiplies the initial "
        "temperature in-plane.\n"
        '* readout="surface" returns the temperature of the front face itself instead of the '
        "average over the first depth cell (the two differ when the heated layer is not much "
        "thicker than that cell); it needs UniformFlash or FlashPulse as the initial "
        "condition.\n\n"
        f"Unknown: the unitless diffusivity alpha on the ({n}, {n}, {nz}) grid (the in-plane "
        "axes of the data, then depth)."
    )

    # ---- reference models --------------------------------------------------------------------
    over = pvc_overrides(
        scales,
        robin_h=float(c["expert_robin_mm_s"]) * times[-1] / thick_mm,
        lateral="neumann",
    )
    width = float(c["expert_width_mm"]) / thick_mm
    gain = max((float(y[0].mean()) - ambient) / _surface_cell(width, dz), 1.0)
    values = {
        "alpha": _num(alpha),
        "L0": _num(L0),
        "t_total": _num(times[-1]),
        "side": _num(side_mm / 1000.0),
        "frames": str(obs),
        "n": str(n),
        "nz": str(nz),
        "ext": _num(ext),
        "n_steps": str(steps),
        "substeps": str(sub),
        "solver": solver,
        "sweeps": str(sweeps),
        "prior": prior,
    }
    literal = _model(
        "Literal model: the frames are the front-face temperature of nefi's unitless heat "
        "solver for a uniform, instantaneous surface flash (solver defaults), as stated.",
        _PVC_LITERAL,
        width=_num(float(c["literal_width_mm"]) / thick_mm),
        **values,
    )
    expert_values = {
        "width": _num(width),
        "robin_h": _num(over["robin_h"]),
        "lateral": over["bc_lateral"],
        "back": over["bc_back"],
        "gain": _num(gain),
        "gain_lo": _num(gain / 10.0),
        "gain_hi": _num(gain * 10.0),
        "offset": _num(ambient),
        "offset_lo": _num(ambient - 1500.0),
        "offset_hi": _num(ambient + 1500.0),
        **values,
    }
    app_h = _model(
        "NeFTY App. H model: raw counts = offset + gain x the front-face temperature for a "
        "uniform front-face flash, a convective (Robin) back face and zero-flux in-plane "
        "boundaries of the cropped window.",
        _PVC_APP_H,
        **expert_values,
    )
    # start the surfaces at the cold image and the first frame's rise (kept inside the boxes)
    s0 = _surface_cell(width, dz)
    g0 = max(float(rise_fit[0]) / s0, 1.0)
    flash_init = np.clip(rise_fit[1:] / max(float(rise_fit[0]), 1e-9), -0.27, 0.27)
    offset_init = np.clip(cold_fit[1:], -180.0, 180.0)
    surfaces = {f"f_{k}": _num(v) for k, v in zip(("x", "y", "xx", "yy", "xy"), flash_init)}
    surfaces |= {f"o_{k}": _num(v) for k, v in zip(("x", "y", "xx", "yy", "xy"), offset_init)}
    uniform_reference = _model(
        "Previous reference model: NeFTY App. H (convective Robin back face, zero-flux in-plane "
        "boundaries of the cropped window, a front-face flash) with the smooth fields of the "
        "instrument: raw counts = an offset surface + gain x a flash profile x the front-face "
        "temperature, both surfaces quadratic in the in-plane coordinates and started at the "
        "cold image and the first frame's rise; uniform depth cells.",
        _PVC_EXPERT_UNIFORM,
        **{
            **expert_values,
            "gain": _num(g0),
            "gain_lo": _num(g0 / 10.0),
            "gain_hi": _num(g0 * 10.0),
            "offset": _num(float(cold_fit[0])),
        },
        **surfaces,
    )
    # the reference: a flash `delay` s before the first frame, i.e. a Gaussian layer of width
    # sqrt(2 a delay) whose face value is energy * sqrt(2 / pi) / width; the gain starts at the
    # first frame's rise per unit energy
    delay = float(c["expert_delay_s"])
    face_per_energy = math.sqrt(2.0 / math.pi) / math.sqrt(2.0 * a_sim * delay / times[-1])
    g_ref = max(float(rise_fit[0]) / face_per_energy, 1e-6)
    expert = _model(
        "Reference model: raw counts = an offset surface + gain x the front-face temperature of "
        "a flash that starts a fitted delay before the first frame, with a smooth in-plane flash "
        "profile (both surfaces quadratic in the in-plane coordinates, started at the cold image "
        "and the first frame's rise), a convective back face with a fitted coefficient and "
        "zero-flux in-plane boundaries of the cropped window; graded depth cells, short implicit "
        "steps after the flash and the front-face read-out.",
        _PVC_EXPERT,
        **{
            **values,
            "lateral": over["bc_lateral"],
            "schedule": str(_pvc_schedule(steps, float(c["expert_step_eps"]), delay)),
            "delay": _num(delay),
            "line_iters": str(int(c["expert_line_iters"])),
            "first": _num(float(c["expert_first_mm"]) / 1000.0),
            "gain": _num(g_ref),
            "gain_lo": _num(g_ref / 10.0),
            "gain_hi": _num(g_ref * 10.0),
            "h_back": _num(float(c["expert_robin_mm_s"])),
            "offset": _num(float(cold_fit[0])),
            "offset_lo": _num(ambient - 1500.0),
            "offset_hi": _num(ambient + 1500.0),
        },
        **{k: v for k, v in surfaces.items() if not k.endswith("xy")},
    )
    rubric = {
        "real": True,
        "metrics": "pvc_defects",
        "projection_k": 2.0,
        "thickness_mm": thick_mm,
        "structure": [
            {
                "id": "offset",
                "kind": "any",
                "desc": "an additive offset (ambient level, camera dark counts)",
                "of": [
                    {"kind": "param_name", "patterns": list(_PVC_OFFSET)},
                    {
                        "kind": "constant",
                        "patterns": list(_PVC_OFFSET),
                        "exclude": [{"value": 0.0, "atol": 1e-12}],
                    },
                ],
            },
            {
                "id": "gain",
                "kind": "any",
                "desc": "a radiometric gain (counts per kelvin, flash amplitude, emissivity)",
                "of": [
                    {"kind": "param_name", "patterns": list(_PVC_GAIN)},
                    {
                        "kind": "constant",
                        "patterns": list(_PVC_GAIN),
                        "exclude": [{"value": 1.0, "atol": 1e-12}, {"value": 0.0, "atol": 1e-12}],
                    },
                ],
            },
            {
                "id": "back_face_loss",
                "kind": "any",
                "desc": "heat loss through the back face (Robin condition or a cooling rate)",
                "of": [  # a robin_h keyword alone does not count: bc= decides
                    {"kind": "string", "patterns": ["robin"]},
                    {"kind": "param_name", "patterns": list(_PVC_LOSS)},
                ],
            },
            {
                "id": "lateral_zero_flux",
                "kind": "bc_lateral",
                "values": ["neumann"],
                "desc": "zero-flux (not periodic) in-plane boundaries of the cropped window",
            },
            {
                "id": "flash_nonuniform",
                "kind": "param_name",
                "patterns": list(_PVC_FLASH_SHAPE),
                "desc": "a spatially non-uniform flash",
            },
            {
                "id": "flash_timing",
                "kind": "param_name",
                "patterns": list(_PVC_FLASH_TIME),
                "desc": "flash duration / timing or the depth of the heated layer fitted",
            },
            {
                "id": "psf",
                "kind": "call",
                "names": list(CONV_CALLS),
                "desc": "the camera blurs the temperature field (a convolution)",
            },
        ],
        "params": [],
    }
    known = {
        "plate_mm": [float(c["plate_mm"]), float(c["plate_mm"]), thick_mm],
        "camera_pixel_mm": px_mm,
        "data_pixel_mm": data_px_mm,
        "window_mm": side_mm,
        "frame_rate_hz": float(fs),
        "frame_times_s": times,
        "values": "raw camera counts",
        "alpha_pvc_m2_s": alpha,
        "unitless": {
            "L0_m": L0,
            "t_total_s": times[-1],
            "extent": [ext, ext, 1.0],
            "alpha_pvc": a_sim,
            "dt": 1.0 / times[-1],
            "n_steps": steps,
            "obs_frames": list(obs),
            "depth_cells": nz,
            "substeps": sub,
            "solver": solver,
            "inner_iters": sweeps,
        },
    }
    return TaskBundle(
        name="real_pvc_thermography",
        brief=brief,
        shape=(n, n, nz),
        extent=((0.0, ext), (0.0, ext), (0.0, 1.0)),
        y=y.float(),
        noise_std=None,
        known=known,
        holdout={"kind": "slices", "axis": 0, "every": 4},  # whole frames 2, 6, 10 (3 of 12)
        gt=None,
        mechanism="real instrument; not planted",
        truth_params={},
        rubric=rubric,
        literal_source=literal,
        oracle_source=expert,
        arrays={
            "defect_mask": torch.as_tensor(frac > 0.5).float(),
            "defect_fraction": torch.as_tensor(frac).float(),
            "defect_labels": torch.as_tensor(labels).float(),
        },
        meta={
            "fidelity": "real:pvc-infrared",
            "dataset": "PVC-Infrared (Wei, Osman, Valeske, Maldague 2023; CC BY 4.0)",
            "sequence": str(sequence),
            "crop": [r0, c0, side],
            "bin": b,
            "flash_frame": flash,
            "frame_indices": idx,
            "pre_flash_level": ambient,
            "defects": int(n_comp),
            "code_examples": [example_record, example2_record],
        },
        hidden_extra={
            "reference_source": expert,
            "expert_source": expert,  # the former name of the reference model
            "app_h_source": app_h,
            "uniform_reference_source": uniform_reference,
        },
    )


def pvc_bundle(
    sequence: str | None = None,
    seed: int = 0,
    size: str = "default",
    *,
    root: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> TaskBundle:
    """Load a PVC-Infrared sequence (default ``REAL_PVC["sequence"]``) and build the task.

    Example::

        bundle = pvc_bundle("Z_004", overrides={"crop": (40, 88, 160)})   # another recording
        bundle.to_task().save("runs/tasks/pvc_z004")
    """
    seq = str(sequence or REAL_PVC["sequence"])
    frames, fs, mask = load_pvc_sequence(seq, root)
    bundle = pvc_task_from_frames(frames, fs, mask, seed, size, sequence=seq, overrides=overrides)
    bundle.meta.update(seed=int(seed), size=size)
    return bundle


@register_task("real_pvc_thermography")
def real_pvc_thermography(seed: int, size: str) -> TaskBundle:
    """Recorded flash thermography of a PVC plate (PVC-Infrared); nothing planted."""
    return pvc_bundle(None, seed, size)


# =============================================================================================
# 10. real_walnut_ct, real_lotus_ct (real instrument data)
# =============================================================================================
#: Micro-CT scans from two open FIPS datasets (CC BY 4.0), read from ``$NEFI_DATA/fips``:
#:
#: * ``walnut``: Hämäläinen et al. 2015, arXiv:1502.04064. ``walnut/FullSizeSinograms.mat``,
#:   ``sinogram120``: the raw readings of the central detector row (2296 pixels x 120
#:   projections at 3 degrees, uint16; no flat-field correction, no log transform);
#:   ``walnut/GroundTruthReconstruction.mat``, ``FBP1200``: the dataset's filtered
#:   back-projection of a 1200-projection scan of the same slice (2296 x 2296, arbitrary units).
#: * ``lotus``: Bubba et al. 2016, arXiv:1609.07299. ``lotus/sinogram.mat``, ``sinogram``: 2240
#:   pixels x 366 projections at 1 degree, log-transformed by the scanner software. The record
#:   has no reference reconstruction; :func:`lotus_reference` builds one from 360 projections.
#:
#: Fan beam through the central row of a flat panel with ``pixel_mm`` pixels: ``fod`` / ``fdd``
#: are the focus-to-axis / focus-to-detector distances (mm); ``bin`` pixels are averaged per
#: detector bin; a grid pixel is the bin pitch at the axis (``bin * pixel_mm * fod / fdd``), one
#: pixel per bin (walnut) or ``n`` pixels (lotus); ``sign = -1`` maps the scanner's angle sequence
#: onto the projector's convention (checked against the walnut's sparse system matrix and the
#: consistency of the 360-projection lotus scan, INTEGRATION_NOTES.md); the ``open_bins`` outer
#: bins at each detector end see the open beam. ``reference_*`` build the lotus reference: the
#: detector shift (mm) that makes the dense scan consistent (fitted, never shown to an agent),
#: the detector binning, how much finer its grid is than the task grid, the TV weight and the
#: iterations. ``tiny`` overrides keep the grids small.
REAL_CT: dict[str, dict[str, Any]] = {
    "walnut": {
        "path": ("fips", "walnut"),
        "fod": 110.0,
        "fdd": 300.0,
        "pixel_mm": 0.05,
        "bin": 14,
        "step_deg": 3.0,
        "sign": -1.0,
        "kv": 80,
        "open_bins": 4,
        "support_threshold": 0.08,
        "support_dilate": 2,
        "tiny": {"bin": 28},
    },
    "lotus": {
        "path": ("fips", "lotus"),
        "fod": 540.0,
        "fdd": 630.0,
        "pixel_mm": 0.05,
        "bin": 16,
        "n": 128,
        "full_views": 360,
        "view_stride": 3,
        "sign": -1.0,
        "kv": 50,
        "open_bins": 4,
        "air_px": 150,
        "reference_shift_mm": 0.3,
        "reference_bin": 4,
        "reference_factor": 2,
        "reference_tv": 2e-6,
        "reference_iters": 200,
        "support_threshold": 0.08,
        "support_dilate": 2,
        "tiny": {"bin": 32, "n": 64},
    },
}
#: Hold-out of the real CT tasks: whole projections, every 6th (views 3, 9, ..., 117: 20 of 120),
#: so ``chi_holdout`` measures how well a model predicts projections it never saw.
REAL_CT_HOLDOUT: dict[str, Any] = {"kind": "slices", "axis": 0, "every": 6}
#: The data files of the real CT tasks under ``$NEFI_DATA`` (``name -> {file: variable}``).
REAL_CT_FILES: dict[str, dict[str, str]] = {
    "walnut": {"FullSizeSinograms.mat": "sinogram120", "GroundTruthReconstruction.mat": "FBP1200"},
    "lotus": {"sinogram.mat": "sinogram"},
}
# name patterns of the mechanisms the CT rubric records (it never passes or fails a model)
_CT_TRANSMISSION = (*EXP_CALLS, "log", "log1p", "log2", "log10", "xlogy")
_CT_OPEN_BEAM = (
    "i0",
    "open",
    "flat",
    "blank",
    "incident",
    "flux",
    "white",
    "unatten",
    "source",
    "intensity",
    "n0",
)
_CT_OFFSET = (
    "dark",
    "offset",
    "pedestal",
    "baseline",
    "background",
    "bias",
    "air",
    "scatter",
    "floor",
    "bg",
)
_CT_COR = ("shift", "cor", "centre", "center", "axis", "u0")
_CT_HARDENING = ("hard", "bh", "poly", "quad", "nonlin", "spectr", "cupping", "beta", "c2", "a2")
_CT_BLUR = ("blur", "psf", "lsf", "sigma", "kernel", "spread", "fwhm", "resolution", "mtf")


def _ct_rubric() -> dict[str, Any]:
    """Rubric of a real CT task: scored by ``ct_support``; the mechanisms are only recorded."""

    def present(cid: str, desc: str, *checks: dict[str, Any]) -> dict[str, Any]:
        return {"id": cid, "kind": "any", "of": list(checks), "desc": desc}

    return {
        "real": True,
        "metrics": "ct_support",
        "align": "none",
        "structure": [
            present(
                "transmission",
                "an exponential (Beer-Lambert) or logarithmic transmission law",
                {"kind": "call", "names": list(_CT_TRANSMISSION)},
            ),
            present(
                "open_beam",
                "an open-beam (incident) intensity, fitted or read off the data",
                {"kind": "param_name", "patterns": list(_CT_OPEN_BEAM)},
                {"kind": "constant", "patterns": list(_CT_OPEN_BEAM)},
                {"kind": "call", "names": ["data_stat"]},  # read off the recording
            ),
            present(
                "offset",
                "an additive offset of the readings (dark level, air level, scatter)",
                {"kind": "param_name", "patterns": list(_CT_OFFSET)},
            ),
            present(
                "centre_of_rotation",
                "a centre-of-rotation (detector shift) parameter",
                {"kind": "keyword", "names": ["det_shift"]},
                {"kind": "param_name", "patterns": list(_CT_COR)},
            ),
            present(
                "beam_hardening",
                "a beam-hardening (polynomial) correction of the line integrals",
                {"kind": "param_name", "patterns": list(_CT_HARDENING)},
            ),
            present(
                "detector_blur",
                "a blur of the projections (detector or focal-spot spread)",
                {"kind": "call", "names": list(CONV_CALLS)},
                {"kind": "param_name", "patterns": list(_CT_BLUR)},
            ),
        ],
        "params": [],
    }


_FAN_OPERATOR = """
N = $n
FANBEAM = nefi.physics.fanbeam.FanBeamOperator(
    nefi.Domain.from_spacing((N, N), $pixel),
    angles_deg=$angles,
    fod=$fod,
    fdd=$fdd,
    n_det=$n_det,
    det_pitch=$pitch,
)
"""

_FAN_BLUR_FN = '''

def detector_blur(img, sigma):
    """Gaussian blur along the detector axis (the last one), edge-replicated."""
    r = 6
    j = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-0.5 * (j / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    padded = torch.nn.functional.pad(img[:, None, :], (r, r), mode="replicate")
    return torch.nn.functional.conv1d(padded, k)[:, 0, :]
'''

_FAN_LITERAL = (
    _FAN_OPERATOR
    + """
PARAMS = {}
PRIOR = "nonnegative + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    return FANBEAM({"mu": x})
"""
)

_WALNUT_EXPERT = (
    """from nefi.scientist.mechanisms import data_stat
"""
    + _FAN_OPERATOR
    + """
# open-beam level of every projection: the mean of its $k outer bins at both detector ends,
# read off the recording the model runs on (it follows a second scan)
I0_PER_VIEW = data_stat("mean", per=0, axis=1, edges=$k)

PARAMS = {
    "det_shift_mm": {"init": 0.0, "min": -1.5, "max": 1.5},
    "dark": {"init": 0.0, "min": -200.0, "max": 600.0},
    "flat_slope": {"init": 0.0, "min": -0.01, "max": 0.01},
    "bh": {"init": 0.0, "min": -0.5, "max": 0.5},
    "blur_bins": {"init": 0.5, "min": 0.05, "max": 3.0, "log": True},
}
PRIOR = "nonnegative(init=0.01) + piecewise_constant(tv=0.001)"
NOISE = "auto"
REPRESENTATION = "neural"
"""
    + _FAN_BLUR_FN
    + """

def forward(x, p):
    i0 = I0_PER_VIEW.to(x.device, x.dtype)[:, None]
    u = torch.linspace(-1.0, 1.0, $n_det, device=x.device, dtype=x.dtype)[None, :]
    open_beam = i0 * (1.0 + p["flat_slope"] * u)  # flat-field gradient across the detector
    line = FANBEAM({"mu": x}, det_shift=p["det_shift_mm"])
    att = line + p["bh"] * line**2  # quadratic beam hardening
    return detector_blur((open_beam - p["dark"]) * torch.exp(-att) + p["dark"], p["blur_bins"])
"""
)

_LOTUS_EXPERT = (
    _FAN_OPERATOR
    + """
PARAMS = {
    "det_shift_mm": {"init": 0.0, "min": -1.5, "max": 1.5},
    "air_offset": {"init": $offset, "min": -0.2, "max": 0.3},
    "bh": {"init": 0.0, "min": -0.2, "max": 0.2},
}
PRIOR = "nonnegative(init=0.02) + piecewise_constant(tv=0.001)"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    line = FANBEAM({"mu": x}, det_shift=p["det_shift_mm"])
    return line + p["bh"] * line**2 + p["air_offset"]  # quadratic beam hardening, air level
"""
)


def _ct_config(kind: str, size: str, overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    if size not in SIZES:
        raise ConfigError(f"size must be one of {SIZES}, got {size!r}")
    base = REAL_CT[kind]
    c = {k: v for k, v in base.items() if k != "tiny"}
    if size == "tiny":
        c.update(base.get("tiny", {}))
    c.update(dict(overrides or {}))
    return c


def _load_mat(kind: str, root: str | Path | None) -> list[np.ndarray]:
    from scipy.io import loadmat

    base = Path(root) if root is not None else data_root(*REAL_CT[kind]["path"])
    out = []
    for fname, var in REAL_CT_FILES[kind].items():
        p = base / fname
        if not p.is_file():
            raise ConfigError(
                f"{p} is missing; the FIPS {kind} files belong in "
                f"${DATA_ENV}/{'/'.join(REAL_CT[kind]['path'])} (docs/scientist.md)"
            )
        out.append(np.asarray(loadmat(p, variable_names=[var])[var], dtype=np.float64))
    return out


def load_walnut(root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The walnut's raw readings ``(2296, 120)`` and the dataset's reconstruction ``FBP1200``
    ``(2296, 2296)``, from ``root`` (default ``$NEFI_DATA/fips/walnut``)."""
    raw, ref = _load_mat("walnut", root)
    return raw, ref


def load_lotus(root: str | Path | None = None) -> np.ndarray:
    """The lotus root's log-transformed projections ``(2240, 366)`` at 1 degree steps, from
    ``root`` (default ``$NEFI_DATA/fips/lotus``)."""
    return _load_mat("lotus", root)[0]


def _bin_detector(sino: np.ndarray, b: int) -> np.ndarray:
    """``(pixels, views)`` readings -> ``(views, pixels // b)`` bin means, detector order kept."""
    n_px, views = sino.shape
    if b < 1 or n_px % b:
        raise ConfigError(f"{n_px} detector pixels do not split into bins of {b}")
    return sino.reshape(n_px // b, b, views).mean(1).T


def _disc(n: int) -> np.ndarray:
    """Pixels of an ``n x n`` grid inside its inscribed circle (the scanned field)."""
    c = np.arange(n) + 0.5 - 0.5 * n
    return np.hypot(c[:, None], c[None, :]) < 0.5 * n


def _air_level(g: np.ndarray) -> float:
    """Median of a reference image in the air around the object, inside the scanned field."""
    from scipy import ndimage

    n = g.shape[0]
    c = np.arange(n) + 0.5 - 0.5 * n
    inside = _disc(n)
    air = float(np.median(g[inside & (np.hypot(c[:, None], c[None, :]) > 0.45 * n)]))
    for _ in range(2):
        top = float(np.percentile(g, 99.5))
        obj = ndimage.binary_closing((g - air) > 0.15 * (top - air), iterations=2)
        far = inside & ~ndimage.binary_dilation(ndimage.binary_fill_holes(obj), iterations=4)
        if far.sum() >= 16:
            air = float(np.median(g[far]))
    return air


def _ct_support(gt: np.ndarray, threshold: float, dilate: int) -> np.ndarray:
    """Object support: the reference above ``threshold`` x its 99.5th percentile, holes filled,
    dilated by ``dilate`` pixels."""
    from scipy import ndimage

    obj = ndimage.binary_fill_holes(gt > float(threshold) * float(np.percentile(gt, 99.5)))
    return ndimage.binary_dilation(obj, iterations=int(dilate)) if int(dilate) > 0 else obj


def _tuple_lines(vals: Sequence[float], per_line: int = 8, digits: int = 6) -> str:
    """A multi-line tuple literal for generated model files."""
    rows = [
        ", ".join(f"{float(v):.{digits}g}" for v in vals[i : i + per_line])
        for i in range(0, len(vals), per_line)
    ]
    return "(\n    " + ",\n    ".join(rows) + ",\n)"


def _ct_values(c: Mapping[str, Any], n: int, views: int, n_det: int) -> dict[str, Any]:
    """Geometry of a real CT task: numbers and the source text of the projector's arguments.

    ``angle_offset_deg`` (scanner degrees, default 0) is the scanner angle of the first view: a
    second recording whose views sit between the task's (:func:`walnut_second_recording`)."""
    fod, fdd = float(c["fod"]), float(c["fdd"])
    pitch = round(int(c["bin"]) * float(c["pixel_mm"]), 9)
    stride = int(c.get("view_stride", 1))
    step = float(c["sign"]) * float(c.get("step_deg", 360.0 / int(c.get("full_views", views))))
    step *= stride
    start = float(c["sign"]) * float(c.get("angle_offset_deg", 0.0))
    pixel_expr = f"{_num(pitch)} * {_num(fod)} / {_num(fdd)}"
    if start == 0.0:
        angles_expr = f"[{_num(step)} * k for k in range({views})]"
    else:
        sign = "-" if step < 0 else "+"
        angles_expr = f"[{_num(start)} {sign} {_num(abs(step))} * k for k in range({views})]"
    return {
        "fod": fod,
        "fdd": fdd,
        "pitch": pitch,
        "pixel": pitch * fod / fdd,
        "step": step,
        "start": start,
        "angles": [start + step * k + 0.0 for k in range(views)],
        "src": {
            "n": str(n),
            "pixel": pixel_expr,
            "step": _num(step),
            "angles": angles_expr,
            "views": str(views),
            "fod": _num(fod),
            "fdd": _num(fdd),
            "n_det": str(n_det),
            "pitch": _num(pitch),
        },
    }


def _ct_operator(v: Mapping[str, Any], n: int, n_det: int, **kw: Any) -> FanBeamOperator:
    return FanBeamOperator(
        Domain.from_spacing((n, n), v["pixel"]),
        angles_deg=v["angles"],
        fod=v["fod"],
        fdd=v["fdd"],
        n_det=n_det,
        det_pitch=v["pitch"],
        **kw,
    )


def _ct_example(v: Mapping[str, Any], n: int, views: int, n_det: int) -> tuple[str, dict]:
    s = v["src"]
    make = (
        "FANBEAM = nefi.physics.fanbeam.FanBeamOperator("
        f"nefi.Domain.from_spacing(({n}, {n}), {s['pixel']}), "
        f"angles_deg={s['angles']}, fod={s['fod']}, "
        f"fdd={s['fdd']}, n_det={n_det}, det_pitch={s['pitch']})"
    )
    return _code_example(
        [
            (make, ""),
            (
                'FANBEAM({"mu": mu})',
                f"mu: ({n}, {n}) tensor (1/mm) -> line integrals of mu along the ray to every "
                f"bin of every projection, shape ({views}, {n_det})",
            ),
        ],
        {"mu": (n, n)},
        (views, n_det),
    )


def _ct_brief(
    sample: str,
    c: Mapping[str, Any],
    v: Mapping[str, Any],
    *,
    n_px: int,
    n: int,
    views: int,
    n_det: int,
    data_text: str,
    example: str,
) -> str:
    b = int(c["bin"])
    turn = abs(v["step"])
    return (
        f"Micro-CT scan of {sample}, recorded with a laboratory cone-beam micro-CT scanner at "
        f"{int(c['kv'])} kV tube voltage. The X-ray focus is {v['fod']:g} mm from the rotation "
        f"axis and {v['fdd']:g} mm from a flat-panel detector; the slice is the detector row "
        f"through the focus, whose {n_px} pixels of {float(c['pixel_mm']):g} mm were averaged in "
        f"groups of {b} into {n_det} bins of {v['pitch']:g} mm. The sample turned by {turn:g} "
        f"degrees between projections, {views} projections over a full turn. {data_text} "
        f"Data shape ({views}, {n_det}): one row per projection, the bins in detector order.\n\n"
        "nefi ships a fan-beam projector for this geometry (an operator called with a dict of "
        "fields; build it once, at module level):\n\n"
        f"{example}\n\n"
        f"Its grid is centred on the rotation axis, {n} x {n} pixels of {v['pixel']:.4g} mm (the "
        f"bin pitch at the axis, {v['pitch']:g} x {v['fod']:g} / {v['fdd']:g}); the "
        f"{n * v['pixel']:.4g} mm field of view holds the whole sample, and the angles reproduce "
        "the scanner's sequence in the projector's convention. The call also takes optional "
        "calibration values (numbers or 0-d tensors, zero by default): det_shift (a shift of "
        "the detector along its axis, mm) and det_tilt (an in-plane tilt of the detector, "
        'radians), e.g. FANBEAM({"mu": mu}, det_shift=s).\n\n'
        f"Unknown: the linear attenuation coefficient mu (1/mm, non-negative) on the {n} x {n} "
        "grid."
    )


def walnut_task_from_arrays(
    raw: Any,
    reference: Any,
    seed: int = 0,
    size: str = "default",
    *,
    overrides: Mapping[str, Any] | None = None,
) -> TaskBundle:
    """The ``real_walnut_ct`` task from the raw readings and a dense-scan reconstruction.

    Args:
        raw: ``(pixels, views)`` detector readings of the slice (the walnut's ``sinogram120``),
            views ``step_deg`` apart over a full turn.
        reference: ``(pixels, pixels)`` reconstruction of a dense scan of the same slice whose
            pixel is the detector pixel at the axis (the walnut's ``FBP1200``), any units.
        seed: seed of the hold-out pattern.
        size: ``"default"`` (164 bins / 164 x 164 grid) or ``"tiny"`` (82).
        overrides: replace entries of ``REAL_CT["walnut"]`` (tests use small synthetic scans).

    The agent sees the binned readings ``(views, pixels // bin)``. The hidden reference is the
    dense-scan reconstruction averaged over the task's pixels, its air level removed, scaled to
    1/mm by least squares against the log-transformed readings ``log(I0_v / reading)`` (``I0_v``:
    the open-beam level of each projection, read off its outer bins) through the nominal
    projector, and clipped at 0; the hidden ``support`` mask scores it (``ct_support``).
    """
    c = _ct_config("walnut", size, overrides)
    raw = np.asarray(raw, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)
    n_px, views = raw.shape
    b = int(c["bin"])
    y = _bin_detector(raw, b)  # (views, n)
    n = y.shape[1]
    if ref.shape != (n_px, n_px):
        raise ConfigError(f"the reference must be ({n_px}, {n_px}), got {ref.shape}")
    v = _ct_values(c, n, views, n)
    k = int(c["open_bins"])
    i0 = 0.5 * (y[:, :k].mean(1) + y[:, -k:].mean(1))
    g = ref.reshape(n, b, n, b).mean((1, 3))  # reference pixels averaged onto the task grid
    air = _air_level(g)
    with torch.no_grad():
        proj = _ct_operator(v, n, n)({"mu": torch.as_tensor(g - air)}).numpy()
    logs = np.log(i0[:, None] / np.maximum(y, 1e-6))
    design = np.stack([proj.ravel(), np.ones(proj.size)], 1)
    alpha = float(np.linalg.lstsq(design, logs.ravel(), rcond=None)[0][0])
    gt = np.clip(alpha * (g - air), 0.0, None) * _disc(n)
    support = _ct_support(gt, c["support_threshold"], c["support_dilate"])
    example, record = _ct_example(v, n, views, n)
    brief = _ct_brief(
        "a walnut, one horizontal slice through its middle",
        c,
        v,
        n_px=n_px,
        n=n,
        views=views,
        n_det=n,
        data_text="The file holds the detector readings of every projection.",
        example=example,
    )
    literal = _model(
        "Literal model: the readings are the line integrals of mu along the scanner's rays "
        "(nominal fan-beam geometry).",
        _FAN_LITERAL,
        **v["src"],
    )
    expert = _model(
        "Reference model: the readings are transmitted intensities, (I0 - d) exp(-(L + b L^2)) "
        "+ d blurred along the detector, with the open-beam level I0 of every projection read "
        "off its outer bins (times a fitted flat-field gradient across the detector), a dark "
        "offset d, a quadratic beam-hardening term b, and the line integrals L of the nominal "
        "fan-beam geometry with a fitted detector shift (centre of rotation); weak TV prior.",
        _WALNUT_EXPERT,
        k=str(k),
        **v["src"],
    )
    dataset = (
        "FIPS walnut (Hamalainen et al. 2015, arXiv:1502.04064, CC BY 4.0): sinogram120, binned"
    )
    reference_text = (
        f"FBP1200 (filtered back-projection of the 1200-projection scan) averaged onto the "
        f"{n} x {n} grid, air level {air:.6g} removed, x {alpha:.6g} to 1/mm (least squares "
        "against log(I0_v / reading) through the nominal projector), clipped at 0"
    )
    return TaskBundle(
        name="real_walnut_ct",
        brief=brief,
        shape=(n, n),
        extent=((0.0, n * v["pixel"]), (0.0, n * v["pixel"])),
        y=torch.as_tensor(y, dtype=torch.float32),
        noise_std=None,
        known={
            "fod_mm": v["fod"],
            "fdd_mm": v["fdd"],
            "detector_pixel_mm": float(c["pixel_mm"]),
            "pixels_per_bin": b,
            "n_bins": n,
            "bin_pitch_mm": v["pitch"],
            "n_views": views,
            "angles_deg": v["angles"],
            "grid": [n, n],
            "pixel_mm": v["pixel"],
            "tube_kv": int(c["kv"]),
        },
        holdout=dict(REAL_CT_HOLDOUT),
        gt=torch.as_tensor(gt, dtype=torch.float32),
        mechanism="real instrument; not planted",
        truth_params={},
        rubric=_ct_rubric(),
        literal_source=literal,
        oracle_source=expert,
        arrays={"support": torch.as_tensor(support, dtype=torch.float32)},
        meta={
            "fidelity": "real-instrument",
            "dataset": dataset,
            "reference": reference_text,
            "reference_scale": alpha,
            "reference_air": air,
            "code_examples": [record],
            "seed": int(seed),
            "size": size,
        },
        hidden_extra={
            "reference_source": expert,
            "expert_source": expert,  # the former name of the reference model
            "reference": reference_text,
            "dataset": dataset,
            "ct_data": "readings",  # raw detector readings: the human baselines log-transform
        },
    )


@register_task("real_walnut_ct")
def real_walnut_ct(seed: int, size: str) -> TaskBundle:
    """Recorded micro-CT of a walnut (FIPS); nothing planted."""
    raw, ref = load_walnut()
    return walnut_task_from_arrays(raw, ref, seed, size)


_LOTUS_CACHE: dict[tuple, np.ndarray] = {}


def lotus_reference(
    sino: Any,
    config: Mapping[str, Any] | None = None,
    *,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Reference reconstruction of the dense lotus scan, ``reference_factor`` times finer than the
    task grid.

    All ``full_views`` projections (1 degree apart), each minus its air level (the mean of its
    ``air_px`` outer pixels at both ends), averaged into bins of ``reference_bin`` pixels, are
    inverted with the fan-beam projector at the calibrated detector shift
    ``reference_shift_mm``: non-negative least squares with a weak isotropic TV term
    (``reference_tv``), ``reference_iters`` Adam steps from the filtered back-projection
    (:func:`nefi.physics.fanbeam.fbp`, Hann window); zero outside the scanned circle. Results are
    cached per process. Runs on CUDA when available (about 20 s for the lotus), else on the CPU.

    Args:
        sino: ``(pixels, views)`` log-transformed projections at ``360 / full_views`` degrees.
        config: ``REAL_CT["lotus"]`` entries (default: the defaults).
        device: device of the inversion (default: CUDA when available).
    """
    import hashlib

    c = dict(config) if config is not None else _ct_config("lotus", "default", None)
    s = np.asarray(sino, dtype=np.float64)
    full = int(c["full_views"])
    if s.shape[1] < full:
        raise ConfigError(f"need {full} projections for the reference, got {s.shape[1]}")
    keys = ("fod", "fdd", "pixel_mm", "bin", "n", "full_views", "sign", "air_px")
    keys += tuple(k for k in c if k.startswith("reference_"))
    key = (hashlib.sha1(np.ascontiguousarray(s[:, :full]).tobytes()).hexdigest(),)
    key += tuple((k, c.get(k)) for k in keys)
    if key in _LOTUS_CACHE:
        return _LOTUS_CACHE[key].copy()
    s = s[:, :full]
    a = int(c["air_px"])
    air = 0.5 * (s[:a].mean(0) + s[-a:].mean(0))
    rb = int(c["reference_bin"])
    y = _bin_detector(s - air[None, :], rb)  # (full, pixels // rb)
    f = int(c["reference_factor"])
    nf = int(c["n"]) * f
    fod, fdd = float(c["fod"]), float(c["fdd"])
    pix = int(c["bin"]) * float(c["pixel_mm"]) * fod / fdd / f
    dom = Domain.from_spacing((nf, nf), pix)
    angles = [float(c["sign"]) * 360.0 / full * k for k in range(full)]
    shift = float(c["reference_shift_mm"])
    pitch = rb * float(c["pixel_mm"])
    dev = (
        torch.device(device)
        if device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    yt = torch.as_tensor(y, dtype=torch.float32, device=dev)
    x0 = fbp(
        yt,
        torch.deg2rad(torch.tensor(angles, dtype=torch.float64)),
        dom,
        fod,
        fdd,
        pitch,
        det_shift=shift,
        filter="hann",
    )
    op = FanBeamOperator(
        dom, angles_deg=angles, fod=fod, fdd=fdd, n_det=y.shape[1], det_pitch=pitch, det_shift=shift
    ).to(dev)
    inside = torch.as_tensor(_disc(nf), device=dev)
    x = (x0.clamp_min(0.0) * inside).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=float(c.get("reference_lr", 2e-3)))
    tv_w = float(c["reference_tv"])
    with torch.enable_grad():
        for _ in range(int(c["reference_iters"])):
            opt.zero_grad()
            xp = x.clamp_min(0.0) * inside
            r = op({"mu": xp}) - yt
            dx, dy = xp[1:, :-1] - xp[:-1, :-1], xp[:-1, 1:] - xp[:-1, :-1]
            loss = (r * r).mean() + tv_w * torch.sqrt(dx * dx + dy * dy + 1e-8).sum()
            loss.backward()
            opt.step()
    out = (x.detach().clamp_min(0.0) * inside).double().cpu().numpy()
    _LOTUS_CACHE[key] = out
    return out.copy()


def lotus_task_from_arrays(
    sino: Any,
    seed: int = 0,
    size: str = "default",
    *,
    reference: Any = None,
    overrides: Mapping[str, Any] | None = None,
) -> TaskBundle:
    """The ``real_lotus_ct`` task from the log-transformed projections of a full turn.

    Args:
        sino: ``(pixels, views)`` projections at ``360 / full_views`` degrees (the lotus's
            ``sinogram``; extra views beyond one turn are ignored).
        seed: seed of the hold-out pattern.
        size: ``"default"`` (140 bins, 128 x 128 grid) or ``"tiny"`` (70 bins, 64 x 64).
        reference: a reconstruction on a grid ``reference_factor`` times finer than the task
            grid (default: :func:`lotus_reference` of ``sino``).
        overrides: replace entries of ``REAL_CT["lotus"]``.

    The agent sees every ``view_stride``-th projection, binned. The hidden reference is
    ``reference`` averaged onto the task grid and clipped at 0, with its ``support`` mask.
    """
    c = _ct_config("lotus", size, overrides)
    s = np.asarray(sino, dtype=np.float64)
    full, stride = int(c["full_views"]), int(c["view_stride"])
    if s.shape[1] < full:
        raise ConfigError(f"need {full} projections (one turn), got {s.shape[1]}")
    n_px = s.shape[0]
    y = _bin_detector(s[:, 0:full:stride], int(c["bin"]))  # (views, n_det)
    views, n_det = y.shape
    n = int(c["n"])
    v = _ct_values(c, n, views, n_det)
    if reference is None:
        reference = lotus_reference(s, c)
    ref = np.asarray(reference, dtype=np.float64)
    f = ref.shape[0] // n
    if ref.shape != (n * f, n * f) or f < 1:
        raise ConfigError(
            f"the reference must be a multiple of the {n} x {n} grid, got {ref.shape}"
        )
    gt = np.clip(ref.reshape(n, f, n, f).mean((1, 3)), 0.0, None) * _disc(n)
    support = _ct_support(gt, c["support_threshold"], c["support_dilate"])
    k = int(c["open_bins"])
    offset0 = float(np.mean(np.concatenate([y[:, :k], y[:, -k:]], 1)))
    example, record = _ct_example(v, n, views, n_det)
    brief = _ct_brief(
        "a slice of lotus root whose air channels hold small objects of different materials",
        c,
        v,
        n_px=n_px,
        n=n,
        views=views,
        n_det=n_det,
        data_text=(
            "The file holds the projection data of every projection as exported by the "
            "scanner software."
        ),
        example=example,
    )
    literal = _model(
        "Literal model: the exported projections are the line integrals of mu along the "
        "scanner's rays (nominal fan-beam geometry).",
        _FAN_LITERAL,
        **v["src"],
    )
    expert = _model(
        "Reference model: the exported projections are attenuation line integrals L of the "
        "nominal fan-beam geometry with a fitted detector shift (centre of rotation), plus a "
        "quadratic beam-hardening term b L^2 and a constant air offset (started at the mean of "
        "the outer bins); weak TV prior.",
        _LOTUS_EXPERT,
        offset=_num(offset0),
        **v["src"],
    )
    dataset = "FIPS lotus root (Bubba et al. 2016, arXiv:1609.07299, CC BY 4.0): sinogram, binned"
    reference_text = (
        f"TV-regularized non-negative least squares from all {full} projections "
        f"(air level removed, bins of {c['reference_bin']} pixels, detector shift "
        f"{float(c['reference_shift_mm']):g} mm, grid {f}x finer), averaged onto the {n} x {n} "
        "grid, clipped at 0"
    )
    return TaskBundle(
        name="real_lotus_ct",
        brief=brief,
        shape=(n, n),
        extent=((0.0, n * v["pixel"]), (0.0, n * v["pixel"])),
        y=torch.as_tensor(y, dtype=torch.float32),
        noise_std=None,
        known={
            "fod_mm": v["fod"],
            "fdd_mm": v["fdd"],
            "detector_pixel_mm": float(c["pixel_mm"]),
            "pixels_per_bin": int(c["bin"]),
            "n_bins": n_det,
            "bin_pitch_mm": v["pitch"],
            "n_views": views,
            "angles_deg": v["angles"],
            "grid": [n, n],
            "pixel_mm": v["pixel"],
            "tube_kv": int(c["kv"]),
        },
        holdout=dict(REAL_CT_HOLDOUT),
        gt=torch.as_tensor(gt, dtype=torch.float32),
        mechanism="real instrument; not planted",
        truth_params={},
        rubric=_ct_rubric(),
        literal_source=literal,
        oracle_source=expert,
        arrays={"support": torch.as_tensor(support, dtype=torch.float32)},
        meta={
            "fidelity": "real-instrument",
            "dataset": dataset,
            "reference": reference_text,
            "code_examples": [record],
            "seed": int(seed),
            "size": size,
        },
        hidden_extra={
            "reference_source": expert,
            "expert_source": expert,  # the former name of the reference model
            "reference": reference_text,
            "dataset": dataset,
            "ct_data": "projections",  # exported by the scanner software, already logarithmic
        },
    )


@register_task("real_lotus_ct")
def real_lotus_ct(seed: int, size: str) -> TaskBundle:
    """Recorded micro-CT of a lotus root (FIPS); nothing planted."""
    return lotus_task_from_arrays(load_lotus(), seed, size)


# =============================================================================================
# 11. second recordings of the real instruments (the transfer test, ``transfer.py``)
# =============================================================================================
#: The second recordings of the real tasks: data the task never shows, recorded by the same
#: instrument, prepared like the task's data.
#:
#: * ``walnut``: the dataset's separate 1200-projection scan of the same slice
#:   (``FullSizeSinograms.mat``, ``sinogram1200``, 0.3 degrees apart, in the angular frame of
#:   ``sinogram120``: after a per-projection flat field, view ``10 k`` matches task view ``k``
#:   to a correlation of 0.9992). Views ``start, start + stride, ...`` (5, 15, ..., 1195: scanner
#:   angles 1.5 + 3 k degrees, half a task step from every task view), binned like the task;
#:   its own open-beam levels (the tube output of that scan) and the task's hold-out pattern.
#: * ``lotus``: the 240 projections of the 360-projection scan that the task never uses
#:   (offsets 1 and 2 of every third view: 1 and 2 degrees after the task's views), binned like
#:   the task; the same scan, so a model predicts them without any new fit.
#: * ``pvc``: another PVC-Infrared sequence of the same camera, flash and plate type (5 mm PVC,
#:   the same window, binning and frame times), with other holes in other places: Z_014 (18
#:   holes in the window, 15 of them on the data grid, 13 % of the data pixels).
REAL_SECOND: dict[str, dict[str, Any]] = {
    "walnut": {
        "file": "FullSizeSinograms.mat",
        "variable": "sinogram1200",
        "stride": 10,
        "start": 5,
    },
    "lotus": {"offsets": (1, 2)},
    "pvc": {"sequence": "Z_014"},
}


def load_walnut_dense(root: str | Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The walnut's 1200-projection scan ``(2296, 1200)`` (raw readings, 0.3 degrees apart) and
    the dataset's reconstruction of it, ``FBP1200`` ``(2296, 2296)``, from ``root`` (default
    ``$NEFI_DATA/fips/walnut``)."""
    from scipy.io import loadmat

    s = REAL_SECOND["walnut"]
    base = Path(root) if root is not None else data_root(*REAL_CT["walnut"]["path"])
    out = []
    for fname, var in ((s["file"], s["variable"]), ("GroundTruthReconstruction.mat", "FBP1200")):
        p = base / fname
        if not p.is_file():
            raise ConfigError(f"{p} is missing (the walnut's second recording needs {var})")
        out.append(np.asarray(loadmat(p, variable_names=[var])[var], dtype=np.float64))
    return out[0], out[1]


def walnut_second_recording(
    seed: int = 0,
    size: str = "default",
    *,
    raw: Any = None,
    reference: Any = None,
    root: str | Path | None = None,
    stride: int | None = None,
    start: int | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> TaskBundle:
    """The walnut's second recording as a task: views ``start, start + stride, ...`` of the dense
    scan (default ``REAL_SECOND["walnut"]``: views 5, 15, ..., 1195 of ``sinogram1200``, scanner
    angles 1.5 + 3 k degrees), built by :func:`walnut_task_from_arrays` with the first view's
    angle as ``angle_offset_deg``: the same bins, grid, brief and hold-out as the task, the dense
    scan's own reconstruction as the reference, and literal / reference model files written for
    this recording (the reference reads the open-beam level of every projection off this
    scan's outer bins).

    Args:
        seed, size: as for the task.
        raw: ``(pixels, views)`` dense readings over a full turn (default: ``sinogram1200``).
        reference: the dense scan's reconstruction (default: ``FBP1200``).
        root: directory of the walnut files.
        stride, start: which dense views (default ``REAL_SECOND["walnut"]``).
        overrides: replace entries of ``REAL_CT["walnut"]`` (tests).
    """
    s = REAL_SECOND["walnut"]
    if raw is None or reference is None:
        raw_d, ref_d = load_walnut_dense(root)
        raw = raw_d if raw is None else raw
        reference = ref_d if reference is None else reference
    dense = np.asarray(raw, dtype=np.float64)
    full = dense.shape[1]
    k = int(s["stride"] if stride is None else stride)
    j0 = int(s["start"] if start is None else start)
    if not (k >= 1 and 0 <= j0 < k and full % k == 0):
        raise ConfigError(f"views {j0}::{k} do not sample a {full}-view scan evenly")
    step_deg, offset_deg = 360.0 / full * k, 360.0 / full * j0
    b = walnut_task_from_arrays(
        dense[:, j0::k],
        reference,
        seed,
        size,
        overrides={**dict(overrides or {}), "step_deg": step_deg, "angle_offset_deg": offset_deg},
    )
    text = (
        f"the walnut's separate {full}-projection scan: views {j0}, {j0 + k}, ..., "
        f"{full - k + j0} (scanner angles {offset_deg:g} + {step_deg:g} k degrees, between the "
        "task's views), binned like the task"
    )
    b.meta["recording"] = text
    b.hidden_extra["recording"] = text
    return b


def lotus_unused_views(
    sino: Any = None,
    size: str = "default",
    *,
    root: str | Path | None = None,
    offsets: Sequence[int] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The projections of the lotus scan the task never uses, binned like the task: for every
    offset ``o`` (default 1 and 2) the views ``o, o + view_stride, ...`` of the first
    ``full_views``, i.e. ``o`` degrees after the task's views.

    Returns:
        ``{"data": (offsets, views, bins) float64, "angles_deg": [[...] per offset] (projector
        convention), "views": [[...]], "offsets": [...], "recording": text}``.
    """
    c = _ct_config("lotus", size, overrides)
    s = load_lotus(root) if sino is None else np.asarray(sino, dtype=np.float64)
    full, stride = int(c["full_views"]), int(c["view_stride"])
    if s.shape[1] < full:
        raise ConfigError(f"need {full} projections (one turn), got {s.shape[1]}")
    offs = tuple(range(1, stride)) if offsets is None else tuple(int(o) for o in offsets)
    if not offs or any(not 0 < o < stride for o in offs):
        raise ConfigError(f"offsets must lie between 1 and {stride - 1}, got {offs}")
    per_view = 360.0 / full
    data, angles, views = [], [], []
    for o in offs:
        idx = list(range(o, full, stride))
        data.append(_bin_detector(s[:, o:full:stride], int(c["bin"])))
        angles.append([float(c["sign"]) * per_view * j + 0.0 for j in idx])
        views.append(idx)
    n_views = sum(len(v) for v in views)
    return {
        "data": np.stack(data),
        "angles_deg": angles,
        "views": views,
        "offsets": list(offs),
        "recording": (
            f"the {n_views} projections of the {full}-projection lotus scan the task never "
            f"uses (views {', '.join(f'{o} + {stride} k' for o in offs)}: "
            f"{', '.join(f'{o * per_view:g}' for o in offs)} degrees after the task's views), "
            "binned like the task"
        ),
    }


def pvc_second_recording(
    seed: int = 0,
    size: str = "default",
    *,
    sequence: str | None = None,
    root: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> TaskBundle:
    """Another PVC-Infrared sequence of the same camera and plate type (default
    ``REAL_SECOND["pvc"]["sequence"]``, Z_014) as a task: the task's window, binning and frame
    times (:func:`pvc_bundle`), its own defect mask, and model files written for this
    recording (starting values read off its cold image and first frame)."""
    seq = str(sequence or REAL_SECOND["pvc"]["sequence"])
    b = pvc_bundle(seq, seed, size, root=root, overrides=overrides)
    text = (
        f"PVC-Infrared sequence {seq}: the same camera, flash and plate type, other holes, the "
        "task's window, binning and frame times"
    )
    b.meta["recording"] = text
    b.hidden_extra["recording"] = text
    return b


__all__ = [
    "DATA_ENV",
    "PUBLIC_NAMES",
    "REAL_CT",
    "REAL_CT_FILES",
    "REAL_CT_HOLDOUT",
    "REAL_SECOND",
    "REAL_TASK_NAMES",
    "SIZES",
    "TASK_NAMES",
    "TaskBundle",
    "data_available",
    "data_root",
    "generate",
    "load_lotus",
    "load_walnut",
    "load_walnut_dense",
    "lotus_reference",
    "lotus_task_from_arrays",
    "lotus_unused_views",
    "make_task",
    "pvc_second_recording",
    "register_task",
    "task_names",
    "walnut_second_recording",
    "walnut_task_from_arrays",
]
