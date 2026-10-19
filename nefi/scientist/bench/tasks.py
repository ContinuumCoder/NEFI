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
"""

from __future__ import annotations

import math
import string
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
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
}
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))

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
EXP_CALLS = ("exp", "exp2", "expm1", "beerlambert")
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
    gt: torch.Tensor
    mechanism: str
    truth_params: dict[str, float]
    rubric: dict[str, Any]
    literal_source: str
    oracle_source: str
    mask: torch.Tensor | None = None
    budget: str = "default"
    arrays: dict[str, torch.Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def public_name(self) -> str:
        """Agent-visible task name: the instrument, never the hidden mechanism."""
        return PUBLIC_NAMES.get(self.name, "task")

    def to_task(self):
        """The :class:`nefi.scientist.task.Task` for this bundle.

        The public part carries a neutral instrument name (:data:`PUBLIC_NAMES`), the brief, the
        data, the constants and the hold-out; :class:`~nefi.scientist.task.HiddenTruth` holds
        the ground truth, the mechanism, the truth parameters (``params``), the rubric and the
        oracle source, and ``hidden.extra`` the benchmark task name, the literal source and how
        the data were made.
        """
        from ..task import HiddenTruth, HoldoutSpec, Task, TaskData

        seed = int(self.meta.get("seed", 0))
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
            },
        )
        return Task(
            name=self.public_name,
            brief=self.brief,
            shape=self.shape,
            data=TaskData(self.y, self.mask, self.noise_std, dict(self.known)),
            extent=self.extent,
            holdout=holdout,
            budget=self.budget,
            hidden=hidden,
            meta={"seed": seed, "size": self.meta.get("size", "default")},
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
                "accept": _accept([emissivity], 0.1),
                "patterns": list(EMISSIVITY_PATTERNS),
                "required": True,
                "desc": "emissivity gain within 10 %",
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


__all__ = [
    "PUBLIC_NAMES",
    "SIZES",
    "TASK_NAMES",
    "TaskBundle",
    "generate",
    "make_task",
    "register_task",
    "task_names",
]
