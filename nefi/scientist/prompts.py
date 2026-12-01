"""Prompts: the protocol and nefi cheat sheet (system prompt), the task brief, stage messages.

The system prompt is static — the same bytes for every task and every turn — so it is cached
by the API and the conversation stays append-only. Everything task-specific goes into the first
user message (:func:`task_prompt`); later stage messages are appended after tool results.
:func:`protocol_document` writes the same protocol for an external agent that drives a
:class:`~nefi.scientist.session.Session` from the command line.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import textwrap
from pathlib import Path
from typing import Any

from .evidence import ACCEPT_CHI, ACCEPT_STRUCTURE, IMPROVEMENT_STOP
from .llm import FINISH_MARKER
from .model_spec import ALLOWED_IMPORTS, EXAMPLE_SOURCE, MAX_PARAMS, MECHANISMS_MODULE, noise_label
from .sandbox import DRY_RUN_TIMEOUT

TOOL_NAMES = (
    "inspect_data",
    "propose_model",
    "run_experiment",
    "screen_residual",
    "polish_model",
    "compare_models",
    "finish",
)
#: the tools a reply without a tool call is reminded of
NUDGE_TOOLS = ("propose_model", "run_experiment", "compare_models", "finish")


def prior_table() -> str:
    """Markdown table of nefi's prior DSL (names, meaning, arguments with defaults)."""
    from ..priors import PRIORS

    by_class: dict[type, list[str]] = {}
    for name, cls in PRIORS.items():
        by_class.setdefault(cls, []).append(name)
    rows = ["| prior (aliases) | meaning | arguments (defaults) |", "|---|---|---|"]
    for cls, names in by_class.items():
        if names[0] == "known_support":
            continue
        try:
            instance: Any = cls()  # effective defaults (some are filled in __post_init__)
        except Exception:  # noqa: BLE001 - priors with required arguments
            instance = None
        args = []
        for f in dataclasses.fields(cls):
            if f.name == "mask":
                continue
            if instance is not None:
                default: Any = getattr(instance, f.name)
            elif f.default is not dataclasses.MISSING:
                default = f.default
            else:
                default = None
            args.append(f"{f.name}={default!r}")
        aliases = ", ".join(names[1:]) or "-"
        rows.append(f"| `{names[0]}` ({aliases}) | {cls.summary} | {', '.join(args) or '-'} |")
    return "\n".join(rows)


_SYSTEM = """\
You are an experimental physicist who discovers the forward model of an instrument from a
single measurement. You work with nefi, a library that inverts any differentiable forward model
written as PyTorch code: a coordinate neural field represents the unknown, the forward model is
enforced exactly, and no training data are needed.

You receive a measurement and a brief that describes the instrument the way a user would. The
brief may leave out a mechanism (a blur, a background, a nonlinearity, the noise model, an
unknown distance, …) or state a constant wrongly. Find the forward model that explains the data
down to the noise with as few nuisance parameters as the evidence requires. The accepted model
is the result of the investigation: it says what the instrument does and estimates its nuisance
parameters, and nefi's reconstruction with it is the image of the unknown.

# Protocol

You work through seven tools:

1. `inspect_data` — statistics of the measurement: value range, noise level (known, or
   estimated as a function of the signal level), spatial correlation, spectrum, thumbnails, and
   for data with more than two axes the mean, std, min and max of every slice along the leading
   axis (`frames`). Call it once, first.
2. `propose_model(source)` — submit a complete model file (below). It is checked statically,
   then its forward runs once in the sandbox, a dry run on the CPU (at most {dry_limit:.0f} s; no
   experiment is used): `PARAMS` at their `init` values and the field constant at the start
   value of its `PRIOR` (1 for `nonnegative`, `positive` and `sparse`, the `init` a prior
   states, the midpoint of `bounded` or `binary`, 0 for `unconstrained`). The file is rejected
   when it fails to load, when `forward` raises (the traceback is shown), or when the output
   does not have the data's shape, holds NaN or infinite values, or does not depend
   differentiably on `x`. Otherwise it receives an id (`v1`, `v2`, …); fix any reported
   problem and resubmit.
3. `run_experiment(model_id)` — nefi inverts the measurement with that model while a fixed
   subset of the observed entries is held out of the fit (random entries, or whole slices of
   the data such as projections or frames; the task states which), and returns the evidence
   packet (and figures when they are enabled). Each call uses one experiment of a fixed budget
   — also when the model fails or the inversion exceeds the wall-clock limit of an experiment
   (stated in the task); results are deterministic, so never re-run a model.
   `run_experiment(model_ids=[…])` runs up to three registered models in one call,
   concurrently when the GPU has room; each counts as one experiment.
4. `screen_residual(model_id, candidates)` — uses no experiment: fits candidate corrections to
   the stored residual of a model that was run, by linear least squares with the field held
   fixed (gains and offsets per slice, per-slice levels read off the border of each slice,
   response polynomials, Gaussian blurs, a scatter halo, smooth drifts and surfaces, sub-pixel
   shifts, lag, support, a Beer–Lambert map; the atlas
   below names them), and reports the share of the misfit each would remove on the fitted and
   on the held-out entries — the held-out share, with coefficients fitted without those
   entries, is the honest number — with the fitted coefficients in natural units.
   `candidates` (names or prefixes) restricts the screen; by default every family that applies
   to the data is screened. Not available when the evidence is the fit on the fitted entries
   only.
5. `polish_model(model_id, budget, restarts)` — reruns a model that was run with a longer
   budget (default `"thorough"`) from the session seed and `restarts` further seeds (default
   2; the first run keeps its `WARM_START`, the others start cold). It counts as one
   experiment, reports the mean and spread of every nuisance estimate over the runs — their
   uncertainty — and its best run becomes the model's evidence, the one `compare_models` and
   `finish` use.
6. `compare_models()` — all experiments in a table, best first.
7. `finish(model_id, summary, discovered_physics)` — end the investigation with your chosen
   model. `summary`: what you tested and what the evidence showed, in a few sentences.
   `discovered_physics`: the mechanisms of the chosen model in physical terms, with parameter
   estimates and units (for example "Gaussian PSF, σ = 1.8 px; gain 1.3; offset 0.05").

Work in cycles: hypothesis → model file → experiment → analysis (with a screen of the residual)
→ revision. Before each tool call, write one or two plain sentences with the hypothesis you are
testing or the decision you took from the last evidence and why; they go into the lab notebook.
After every tool round a status line gives the experiments used and the best model so far with
the rule that chose it: the accepted model with the lowest score, or the lowest score while none
is accepted. Call `finish` when the best model is accepted and a further revision is unlikely to
improve it, or when the experiments are spent; with an experiment left, polish the chosen model
first. A revision that scores worse counts as no improvement; once the physics is accepted, do
not spend experiments on prior-strength tweaks. After a first acceptance, one confirmation
experiment that tests the remaining untested claim of the brief (a stated constant, the
linearity of the response) is good practice; stop after it unless it improves the score by more
than the stop threshold.

# The model file

```python
{example}
```

Rules, checked when the file is proposed (statically, then by the dry run of its forward):

- Imports only from {imports} and, by name, the building blocks of
  `{mechanisms}` (the cheat sheet lists them), for example
  `from {mechanisms} import affine_response`. No file, network or system access
  (`open`, `os`, `sys`, `subprocess`, `torch.load`, `numpy.save`, …), no `exec`, `eval`,
  `compile` or `getattr`, no private (`_name`) or dunder attributes, no assignments into
  imported modules.
- `PARAMS`, `PRIOR`, `NOISE`, `REPRESENTATION`, `BUDGET` and `WARM_START` are literal
  constants (numbers, strings, dicts) assigned once at top level; when omitted they default to
  `{{}}`, `"nonnegative"`, `"auto"`, `"neural"`, for `BUDGET` the task budget, and no warm
  start.
- `WARM_START = "v3"` (optional) starts the inversion from the stored solution of `v3`, which
  must have run successfully: every `PARAMS` entry with the same name starts at v3's estimate,
  and the field starts at v3's reconstruction when this file's `REPRESENTATION` and `PRIOR`
  reproduce it (otherwise it starts fresh); a restored field then continues without
  re-annealing at 0.3 × the learning rate, and one that already fits to the noise floor is kept
  as it is. `run.decisions.init` of the evidence says what was restored. Use it when a revision
  adds a mechanism to `v3`, so the comparison tests the mechanism rather than a new
  optimization path.
- `forward(x, p)`: `x` is the unknown field, a tensor with the task's unknown shape; `p` maps
  each parameter name to a 0-d tensor in natural units. Return the predicted measurement with
  exactly the data's shape (complex outputs are compared as real and imaginary parts). Use
  differentiable torch operations end to end (no `.item()`, `.numpy()`, `.detach()`, `argmax`,
  rounding), create tensors with `device=x.device, dtype=x.dtype`, and combine the values of
  `p` with torch functions (not `math`), or they cannot be estimated. The forward is called
  thousands of times on the native grid: keep it vectorized and fast. It must return finite
  values wherever the fit may go, starting with the dry run's constant field: guard the
  operations that leave their domain — an exp that underflows to 0 followed by a log gives
  −ln 0 = inf (write −ln(exp(−a)) as a, or clamp the argument of a log), divisions by a
  vanishing denominator, sqrt or log of a negative number.
- `PARAMS`: at most {max_params} entries `{{"init": v0, "min": lo, "max": hi, "log": bool}}`
  (plus `"per_scan": True` for a quantity that changes between recordings of the same
  instrument, such as an open-beam level, an ambient offset or a flash amplitude; the other
  parameters describe the instrument and are frozen when the model is transferred to a second
  recording).
  Bounds are required and finite; use `"log": True` (with `min > 0`) for scale-like quantities
  such as widths, gains and rates. Each parameter is optimized through a sigmoid on its box,
  jointly with the field, so it never leaves `[min, max]`.
- The file cannot read anything: write the constants of the brief (pixel sizes, wavelengths,
  angles, distances) into it. The stated constants of a brief may be wrong: a suspect one can
  be bracketed as a parameter around the stated value and estimated.
- The one window onto the data is `data_stat(stat, per, axis=…, edges=… or index=…)` of
  `{mechanisms}`: a statistic (`"mean"`, `"median"`, `"min"`, `"max"`) of the measurement
  of the current recording, one value per slice along axis `per`, over the other axes —
  restricted to the first and last `edges` indices along `axis`, or to `index=(lo, hi)` along
  it — as a constant tensor (no gradient). Call it at module level or in `forward`. It reads
  every observed entry, held-out ones included, so a held-out slice gets the value of its own
  region; the evidence lists the statistics a model used (`data_stats`) and the share of the
  held-out entries inside their regions (`data_stat_holdout_fraction`). Each distinct
  statistic counts as one parameter in the score, at most four per model. When the model is
  transferred to a second recording, the statistics are read off that recording.
- Module-level code runs once, when the file is loaded: build operators, kernels, grids and
  constant tensors there (for example a nefi operator the brief names, called in `forward` as
  the brief shows) instead of in every call of `forward`. Module-level tensors start on the
  CPU, so move them with `.to(x.device, x.dtype)` inside `forward`; nefi operators follow the
  device of their input. `try`/`except` is allowed.
- The module docstring states the hypothesis in one paragraph.

# nefi cheat sheet

`PRIOR` — what you know about the unknown, as a `+`-separated prior DSL string. Exactly one
head prior fixes the value range; the others add penalties. Numbers are relative strengths,
e.g. `piecewise_constant(tv=0.03)` is three times the default TV strength 0.01.

{priors}

`scale` needs the degree of homogeneity of the forward (`scale(homogeneity=1)` when it is
linear); `known_support` is not available in model files (it needs a mask tensor). Examples:
`"nonnegative + piecewise_constant"` (shapes with edges), `"nonnegative + sparse"` (point
sources), `"bounded(lo=0.003, hi=0.25) + smooth"` (a physical bracket, a smooth medium),
`"unconstrained + tv"` (a signed field).

The noise reference. When the task states its noise (a σ or a noise model), that is the
reference. Otherwise nefi estimates a noise map from the measurement alone: σ as a function of
the local signal level (the noise level function of `inspect_data`, `noise.level_function`),
turned into a σ per entry from the local level of the data. It depends on no model, so every
model shares it; where the data have structure finer than the sampling (sharp edges, fine
fringes) it is an upper bound. Every χ of the evidence, the residual statistics, the score and
the acceptance use this reference, whatever a model's `NOISE` says.

`NOISE` — how the model is fitted. `"auto"`: least squares with one noise level σ, stopping at
the noise floor (RMSE ≤ σ); σ is the stated one, else nefi's single estimate from the data (the
noise map judges the fit, it never weights it); when the task states a noise model, `"auto"`
uses it. `"gaussian"`: the same least squares with one σ.
`"poisson"`: Poisson likelihood for counts, stopping at the Poisson noise floor (a mean
deviance of 1 per fitted entry); predictions must stay positive (non-negative prior, positive
offset). `"robust"`: Huber loss for outliers, without a noise-floor stop. A number: a known σ.
The noise-floor stops are checked only once the annealing of the field has finished.

Signal-dependent noise is a dict of fixed numbers: `{{"kind": "affine", "a": a, "b": b}}` means
σ = a + b·|prediction| per entry, and `{{"kind": "poisson_gaussian", "gain": g, "read": r}}`
means σ² = g·max(prediction, 0) + r² (shot noise of g data units per detected quantum plus a
read noise r). The data term is then the weighted least squares mean((y − prediction)² / σ²)
with σ per entry taken from the data during the fit, and the fit stops at a mean
(residual / σ)² of 1 per fitted entry. Read a and b (or g and r) off the noise level function
of `inspect_data` (`noise.by_level`; `noise.by_level_fits` holds both dicts fitted to it by
least squares) rather than tuning them. When the task's noise is not known, `NOISE` changes
only the fit: the evidence still judges the model by the shared map, so
no `NOISE` can loosen its own test, and reports the χ under the noise the model was fitted
with beside it
(`own_noise`, `chi_fit_own_noise`, `chi_holdout_own_noise`; for `"auto"` on a map that varies
over the entries, the χ under the one fitted level).

`REPRESENTATION` — `"neural"` (coordinate MLP with annealed Fourier features; the default and
the strongest prior), `"hash"` (multiresolution hash grid; sharp or fine detail), `"grid"` (one
value per grid point; the weakest prior), `"lowrank"` (sums of separable products; large,
nearly separable fields).

`BUDGET` (optional) — `"quick"`, `"default"`, `"thorough"` or a number of steps; it can only
lower the task budget. Leave it out to use the task budget; `"quick"` makes a cheap screening
run.

`{mechanisms}` — tested building blocks a model file may import. All are
differentiable torch functions; their parameters may be numbers or the 0-d tensors of `p`, so
nefi estimates them. They model; which mechanisms the data need is still the hypothesis.

{blocks}

# Reading the evidence

- `chi_fit`, `chi_holdout`: RMS of the residual in units of σ on the fitted and on the
  held-out entries (held-out entries are never fitted). σ is the noise reference: known, or
  the noise map of the data, the same for every model; on a task that states a noise model,
  with `NOISE = "poisson"` every entry has its own σ = sqrt(prediction), with a
  signal-dependent `NOISE` dict the σ of the prediction under it. χ ≈ 1: the data are
  explained down to the noise; χ ≫ 1: physics is missing or wrong; χ < 0.8: noise is being
  fitted. A `chi_holdout` well above `chi_fit` means the field memorizes noise or stands in for
  missing physics: a correct forward model predicts held-out entries as well as fitted ones.
  When whole slices are held out, `chi_holdout` measures how well the model predicts slices
  it never saw, and `chi_by_slice` gives χ per slice along that axis (every held-out slice;
  the fitted ones, or their range and the worst three): unseen slices predicted as well as the
  fitted ones are the strongest evidence for the physics, and a few bad slices point to an
  effect that differs between slices.
- `sigma`, `sigma_source`, `sigma_data`: the σ of the χ values (the RMS of the map over the
  fitted entries when σ varies per entry) and where it comes from, and the noise level of the
  data themselves (the same for every model). `own_noise`, `chi_fit_own_noise`,
  `chi_holdout_own_noise`: the χ under the model's own `NOISE` when it differs from the
  reference; they are not used for the acceptance.
- `residual` (data − prediction in units of σ, fitted entries): `mean` (bias), `std`, `skew`,
  `kurtosis`, `frac_beyond_3sigma` (0.003 for Gaussian noise), `lag1_autocorr` per axis (≈ 0
  when white), `low_freq_fraction` against its white-noise value `low_freq_white`,
  `corr_with_prediction`, `variance_trend` (correlation of |residual| with the prediction),
  `edge_ratio` (residual energy on the strongest edges of the prediction over the rest; ≈ 1 when
  white), `by_prediction` (mean and rms residual per quintile of the prediction), and
  `structure_score` in [0, 1] (0 = white).
- `score = |ln χ_holdout| + 0.5·structure_score + 0.02·n_params`, lower is better (χ_fit when
  nothing is held out). A model is accepted when {lo} ≤ χ_holdout ≤ {hi} and
  structure_score < {smax}. Of two models with comparable scores, the simpler one is the better
  science.
- `params`: estimates in natural units. `params_at_bound`: estimates within 5 % of an edge of
  their bracket, measured in the parameter's own coordinate (log space for `"log": True`):
  widen the bracket, or the mechanism is wrong. `param_sensitivity`: relative change of the
  misfit for a relative ±10 % change of each value with the field fixed (≈ 0: the data do not
  constrain it, or only together with the field); not meaningful for parameters near zero,
  where ±10 % is a vanishing step.
- `field`: range, sparsity (fraction of entries below 0.1 % of the maximum), total variation and
  dynamic range of the reconstruction. `run`: steps, stop reasons (`discrepancy` = the noise
  floor was reached), time, nefi's automatic decisions.
- Figures, when enabled: `panel` (data | prediction | residual in σ | reconstruction; data with
  more than two axes are shown as up to three rows — the first, middle and last slice along
  the leading axis, named in the titles — so use the per-slice numbers of `inspect_data` and
  the residual statistics for the other slices), `panel_misfit` (the same without the
  residual), `residual_spectrum` (flat at 1 for white noise; an excess at low |f| is a missing
  smooth effect), `fit_curve` (the data loss per step — for `NOISE = "poisson"` the mean
  Poisson deviance per fitted entry, whose noise floor is 1 — and data against prediction for
  fitted and held-out entries: curvature means a nonlinearity, a slope other than 1 a gain).

# How to find the physics

- List the candidate mechanisms before you start: blur or point-spread function, gain and
  offset, saturation or another nonlinearity, the noise model, geometry or propagation distance,
  background, boundary conditions, wrong constants in the brief. The mechanism atlas below lists
  the standard non-idealities of common instruments.
- Test the literal model of the brief first, then add one mechanism per revision and let the
  evidence decide.
- Screen before you spend an experiment: `screen_residual` on the latest model ranks the
  candidates by the share of the held-out misfit each would remove, at no cost. The field is
  held fixed, so a screen under-states what the field has absorbed (a missing blur shows mostly
  on held-out entries; the screen's `warning` says when that is the case) and a family with
  many coefficients removes fitted misfit by chance (compare with `chance`): treat the ranking
  as a shortlist, and take its coefficients as starting values and brackets for the next model.
- Test breadth in parallel: when two or three mechanisms remain plausible, write one revision
  per mechanism — each the current best model plus that mechanism, with `WARM_START` from it —
  and run them in one `run_experiment(model_ids=[…])` call. Keep the winner, then screen again.
- Polish at the end: the optimizer stops where its budget ends, not where the physics does.
  With an experiment left, `polish_model` on the chosen model reruns it longer from several
  seeds; quote its estimates with their spread in `discovered_physics`.
- A warm start from a model that stopped at the noise floor (`run.stop` ends in
  `discrepancy`) keeps that field as it is whenever the revision meets the floor at once, so
  the revision cannot move the field: warm start such a revision from an earlier model that
  stopped above the floor, or start it cold.
- Keep PARAMS few, with physically plausible brackets: every parameter costs 0.02 in the score
  and can trade off against the field.
- Let the residual structure discriminate:
  - smooth, low-frequency residual (high `low_freq_fraction`, large `lag1_autocorr`): a missing
    smooth effect such as a background, uneven illumination or a wrong boundary condition;
  - residual correlated with the prediction (`corr_with_prediction`, a trend across
    `by_prediction`, a curved data-versus-prediction scatter): a gain or a nonlinearity
    (saturation, exponential attenuation);
  - residual concentrated at edges (`edge_ratio` ≫ 1, dipoles along edges in the panel): blur,
    defocus, a wrong geometry or distance;
  - a constant bias (`mean` ≠ 0, the same offset in every quintile): an offset or background;
  - residual magnitude growing with the signal (`variance_trend` > 0, rms rising across
    `by_prediction`, noise rising with the level in `inspect_data`): Poisson or other
    signal-dependent noise; the noise map already follows the level when the task's noise is
    not known; to fit with it explicitly, try `NOISE = "poisson"` for counts, else an `affine`
    or `poisson_gaussian` `NOISE` dict read off `noise.by_level`.
- Start blur widths and other smoothing parameters in the upper part of their bracket: the field
  can imitate a blur that is too narrow but not one that is too wide, so a fit that starts wide
  comes down to the true width, while one that starts narrow can stall.
- Mind degeneracies: a global gain on a linear model trades off exactly against the amplitude of
  the field unless the prior fixes the scale (`bounded`, `binary`, `conserved`), and an offset
  trades off against a constant field. Add such parameters when the physics or the prior pins
  them, and check `param_sensitivity` (computed with the field fixed, so it cannot see a trade-off
  with the field). `field.min` is the check for an offset-versus-floor degeneracy: when the
  reconstruction floor sits well above zero on a dark background, the offset belongs to the
  instrument, not to the field. A blur width trades off against the sharpness of a free field:
  unless the prior fixes the levels of the unknown, a fitted width can settle below the true one
  with an equally good score, so replace a stated (measured) width only when the evidence
  rejects it by more than the noise of `chi_holdout`.
- A model that fits the fitted entries but not the held-out ones is not the physics, however
  low its `chi_fit`. A white residual does not mean the physics is right: without a
  band-limiting mechanism such as a blur, a free field fits the noise at every frequency, so the
  signature of a missing blur on smooth data is `chi_fit` < 0.8 together with `chi_holdout` >
  1.25, not residual structure.
- With a few hundred held-out entries the standard error of `chi_holdout` is about 5 %; treat
  score differences below that as ties and prefer the simpler model.
- The padding of a convolution or propagation is part of the hypothesis: zero padding makes a
  dark surround an assumption, replicate or reflect padding does not; the choice changes what an
  offset parameter means.
- When a constant of the brief looks wrong, estimate it as a parameter with a bracket around the
  stated value and report the estimate.
- When the brief fixes the levels of the unknown (a binary or two-level target, known
  concentrations), intermediate values and soft edges in the reconstruction are themselves
  evidence of a blur or a resolution mismatch, even when the residual shows no edge signature:
  a free field imitates the blur, the prior reveals it.
- The default TV strength (0.01) can be far too strong for recorded data. When the screen
  asks for sharpening (a negative blur) and the reconstruction looks cartoon-like (flat
  patches, lost texture), the prior is smoothing away what the data resolve: scan the TV
  strength early — weaker (`piecewise_constant(tv=0.003)`, `tv=0.001`) and none — in one
  parallel call, before adding instrument mechanisms.
- The noise map of the data is an upper bound where the data have structure finer than their
  sampling, so a good model can reach a χ somewhat below 1 there; compare models by
  `chi_holdout` and its per-slice values, which share the same map.
- A quantity that changes from slice to slice without a law (a source output that drifts and
  jumps between projections, a lamp that flickers between frames) is better read from the data
  with `data_stat`, where some entries see it directly, than parametrized: a parametrization
  fitted to one recording need not hold on another.
- A `NOISE` dict changes the balance between the data term and the prior, not only the
  weighting of the entries: the same `PRIOR` regularizes differently under it. Judge a
  revision that changes `NOISE` like one that changes the prior strength, and rescan the
  strength when the reconstruction changes character.

{atlas}
"""

#: the building blocks of the cheat sheet: (call, what it models, parameters)
BLOCK_TABLE: tuple[tuple[str, str, str], ...] = (
    (
        "`affine_response(y, gain, offset)`",
        "detector gain and dark level: `gain·y + offset`",
        "gain per unit of signal, offset in data units (numbers or maps)",
    ),
    (
        "`bounded_polynomial(y, coeffs, order, scale)`",
        "smooth nonlinear response `y + scale·Σ c_k (y/scale)^k`, k = 2 … order, with y/scale "
        "clipped to ±2 (beam hardening, a slightly nonlinear detector)",
        "dimensionless `c_k`; `scale` a fixed signal level (the data's typical maximum)",
    ),
    (
        '`per_slice_drift(y, coeffs, axis=0, basis="poly", mode="gain")`',
        "slow drift along projections or frames: `y·(1 + Σ c_k φ_k(s))`, or "
        '`y + Σ c_k φ_k(s)` with `mode="offset"`',
        '`c_k` (relative, or data units); `φ_k` Legendre polynomials (`"poly"`) or cos/sin '
        'pairs over the record (`"fourier"`)',
    ),
    (
        '`separable_gaussian_blur(x, sigma, padding="replicate", axes=None)`',
        "Gaussian point-spread function, detector or focal-spot blur",
        "`sigma` in pixels, one value or one per axis; `axes=(-2, -1)` blurs each frame",
    ),
    (
        "`scatter_kernel(y, amplitude, width, axes=None)`",
        "scatter, glare, stray light: `y + amplitude·(G_width ∗ y)`",
        "amplitude (a fraction), width in pixels (wide)",
    ),
    (
        "`support_mask(x, radius_or_mask, axes=None, soft=0.0)`",
        "the unknown vanishes outside a disc around the grid centre, or outside a mask",
        "radius in pixels",
    ),
    (
        "`saturation(y, level, knee)`",
        "soft clipping at the full-well or ADC level",
        "level and knee width in data units",
    ),
    (
        "`beer_lambert(path, I0, dark=0.0)`",
        "transmission: `dark + I0·exp(−path)`",
        "I0 and dark in data units",
    ),
    (
        "`affine_noise(level, a, b)`, `poisson_gaussian_noise(level, gain, read)`",
        "σ per entry of the `NOISE` dicts (for checks; `NOISE` itself stays a literal)",
        "as in `NOISE`",
    ),
    (
        "`data_stat(stat, per, axis=None, edges=None, index=None)`",
        "a statistic of the measurement per slice, read off the data as a constant that follows "
        "the recording: a level that changes from slice to slice without a law (the open beam "
        "of every projection off bins that see no object)",
        '`stat`: `"mean"`, `"median"`, `"min"`, `"max"`; `per`: the slice axis; `axis` with '
        "`edges=k` (first and last k) or `index=(lo, hi)`: the region; at most four per model, "
        "each counted as a parameter",
    ),
)

#: the mechanism atlas: (family, [(mechanism, signature, screening candidates, model with)])
ATLAS: tuple[tuple[str, tuple[tuple[str, str, str, str], ...]], ...] = (
    (
        "X-ray CT (projections × detector bins)",
        (
            (
                "raw intensities, not line integrals",
                "strongly curved data against prediction; misfit largest in the object's shadow",
                "beer_lambert",
                "`beer_lambert`",
            ),
            (
                "detector response: dark level, gain, flat field",
                "bias in the air region; slope or curvature against the prediction",
                "gain_offset, poly2, gain_surface",
                "`affine_response` (maps allowed)",
            ),
            (
                "source output drift, steps between projections",
                "χ by slice trends or jumps over the projections; a per-projection bias in "
                "the air region",
                "border_axis0, slices_axis0, drift_poly, drift_fourier",
                "when detector bins at the ends see no object: their level per projection with "
                "`data_stat` (it follows the recording); else `per_slice_drift`",
            ),
            (
                "beam hardening",
                "cupping: residual growing with the path length; curvature against the prediction",
                "poly2, poly3",
                "`bounded_polynomial` on the line integrals",
            ),
            (
                "scatter",
                "smooth halo inside and around the shadow; excess low-frequency power",
                "scatter, offset_surface",
                "`scatter_kernel` on the intensities",
            ),
            (
                "centre of rotation, detector shift or tilt, angles",
                "antisymmetric residual at the object's edges along the detector; sinusoidal "
                "over a turn",
                "shift, shift_drift",
                "geometry parameters of the projector",
            ),
            (
                "afterglow, detector lag",
                "the residual follows the previous projection",
                "lag",
                "a fraction of the previous projection",
            ),
            (
                "detector pixel gain or offset (rings)",
                "stripes at fixed detector bins through every projection",
                "slices_axis1",
                "a per-bin gain or offset",
            ),
            (
                "focal spot and detector blur",
                "edge dipoles along the detector; high-frequency residual",
                "blur_last",
                "`separable_gaussian_blur` along the detector",
            ),
            (
                "excess sharpness along the detector (projector footprint, binning, export "
                "processing)",
                "the screen's `blur_last` candidate fits a NEGATIVE blur; residual hatching along "
                "the traces",
                "blur_last",
                "an unsharp mask along the detector (`separable_gaussian_blur` with a negative "
                "weight) or sub-ray averaging over the bin",
            ),
            (
                "attenuation outside the object",
                "predicted structure where the rays miss the object",
                "support_radius, support_rows, support_hull",
                "`support_mask`",
            ),
        ),
    ),
    (
        "Optical and fluorescence cameras (images or frame stacks)",
        (
            (
                "point-spread function, defocus",
                "edge dipoles; `chi_fit` < 0.8 with `chi_holdout` > 1.25 on smooth data",
                "blur",
                "`separable_gaussian_blur`",
            ),
            (
                "gain and offset (dark level)",
                "constant bias; slope against the prediction",
                "gain_offset",
                "`affine_response`",
            ),
            (
                "fixed pattern, row or column noise",
                "stripes along rows or columns, the same in every frame",
                "slices_axis, offset_surface",
                "an offset map",
            ),
            (
                "uneven illumination, vignetting",
                "smooth multiplicative trend over the field",
                "gain_surface",
                "`affine_response` with a gain map",
            ),
            (
                "exposure or lamp output changing from frame to frame",
                "χ by slice jumps between frames; a per-frame bias in a region the object "
                "does not reach",
                "border_axis0, slices_axis0",
                "the level of that region per frame with `data_stat`",
            ),
            (
                "background, stray light, glare",
                "smooth additive trend; bias in dark regions",
                "offset_surface, scatter",
                "`scatter_kernel`, an offset map",
            ),
            (
                "saturation",
                "flattening at the top of data against prediction",
                "poly3",
                "`saturation`",
            ),
            (
                "photon and read noise",
                "`variance_trend` > 0; σ rising with the level in `noise.by_level`",
                "",
                "a `NOISE` dict (`noise.by_level_fits`)",
            ),
        ),
    ),
    (
        "Thermography (frames of a surface temperature or radiance)",
        (
            (
                "camera gain, offset and fixed pattern",
                "the same pattern in every frame",
                "offset_surface, slices_axis0",
                "`affine_response` with maps",
            ),
            (
                "emissivity or responsivity map",
                "a pattern that scales with the signal",
                "gain_surface",
                "a gain map",
            ),
            (
                "non-uniform heating (flash, lamp)",
                "a multiplicative pattern strongest in the early frames",
                "gain_surface",
                "an amplitude map of the initial heating",
            ),
            (
                "pulse duration and timing",
                "the first frames off while the later ones fit; χ by slice worst at the start",
                "slices_axis0, drift_poly",
                "a finite pulse or a time offset",
            ),
            (
                "convection and radiation losses",
                "late frames systematically too warm or too cold",
                "drift_poly, slices_axis0",
                "a face loss (Robin) coefficient",
            ),
            (
                "lateral boundaries",
                "residual concentrated at the window edges",
                "offset_surface, support_hull",
                "the in-plane boundary conditions",
            ),
            (
                "reflections",
                "a static additive pattern",
                "offset_surface",
                "an offset map",
            ),
            (
                "early transient of a thin surface layer",
                "only the first frame misfits",
                "slices_axis0",
                "finer depth resolution near the surface",
            ),
        ),
    ),
    (
        "In-line holography",
        (
            (
                "propagation distance",
                "fringes mismatched around edges, worse at high spatial frequency",
                "blur, shift",
                "the distance as a parameter",
            ),
            (
                "wavelength or pixel pitch",
                "fringe spacing scaled across the field",
                "",
                "the constant as a parameter",
            ),
            (
                "partial coherence, detector blur",
                "fringe contrast decaying with spatial frequency",
                "blur",
                "`separable_gaussian_blur`",
            ),
            (
                "uneven illumination",
                "smooth multiplicative trend",
                "gain_surface",
                "a gain map",
            ),
        ),
    ),
    (
        "Spin-defect (NV) sensing",
        (
            (
                "background rate",
                "a constant offset in the rates",
                "gain_offset",
                "`affine_response`",
            ),
            (
                "standoff distance",
                "features too sharp or too broad",
                "blur",
                "the standoff as a parameter",
            ),
            (
                "readout gain",
                "a slope against the prediction",
                "gain_offset",
                "`affine_response`",
            ),
        ),
    ),
)

_ATLAS_HEAD = """\
# Mechanism atlas

The standard non-idealities of common instrument families, the signature each leaves in the
evidence of a model that lacks it, the `screen_residual` candidates that test it (by name or
prefix: `slices_axis` covers every axis) and the block or parameter that models it. The atlas
says what to test, not what a given instrument has."""

_BLOCKS_TAIL = """\
The screen reports drift coefficients in the basis of `per_slice_drift`, polynomial
coefficients for `bounded_polynomial` with the `gain` and `offset` of `affine_response`, and
for its `border_axis{a}` candidates the `data_stat` call that reads the same level."""


def _md_table(header: tuple[str, ...], rows: Any) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def blocks_table() -> str:
    """Markdown table of the building blocks of :mod:`nefi.scientist.mechanisms`."""
    return _md_table(("block", "what it models", "parameters"), BLOCK_TABLE) + "\n\n" + _BLOCKS_TAIL


def atlas_text() -> str:
    """The mechanism atlas (markdown): per instrument family, mechanism, signature, screening
    candidates and the block that models it."""
    parts = [_ATLAS_HEAD]
    for family, rows in ATLAS:
        shown = [
            (m, s, ", ".join(f"`{c.strip()}`" for c in scr.split(",")) if scr else "—", b)
            for m, s, scr, b in rows
        ]
        parts.append(
            f"{family}:\n\n" + _md_table(("mechanism", "signature", "screen", "model with"), shown)
        )
    return "\n\n".join(parts)


@functools.lru_cache(maxsize=1)
def system_prompt() -> str:
    """The static system prompt (protocol, model-file contract, nefi cheat sheet, guidance and
    the mechanism atlas)."""
    return _SYSTEM.format(
        example=EXAMPLE_SOURCE.rstrip(),
        imports=", ".join(f"`{m}`" for m in ALLOWED_IMPORTS),
        mechanisms=MECHANISMS_MODULE,
        max_params=MAX_PARAMS,
        priors=prior_table(),
        blocks=blocks_table(),
        atlas=atlas_text(),
        lo=ACCEPT_CHI[0],
        hi=ACCEPT_CHI[1],
        smax=ACCEPT_STRUCTURE,
        dry_limit=DRY_RUN_TIMEOUT,
    )


def budget_description(budget: str | int, shape: Any) -> str:
    """``"default (750 steps)"``-style description of a nefi budget on a grid."""
    from ..auto import budget_steps

    try:
        steps = budget_steps(budget, shape)
    except Exception:  # noqa: BLE001
        return str(budget)
    return f"{budget} ({steps} steps)" if isinstance(budget, str) else f"{steps} steps"


#: wall-clock limit of one experiment when none is given (s)
DEFAULT_EXPERIMENT_TIMEOUT = 900.0

_REAL_DATA = (
    "This is a recording of a real instrument. Nothing was planted, and no model is known to "
    "explain these data down to the noise: the brief describes the experiment, not the physics "
    "of the instrument. Your model is scored after the investigation against the methods "
    "practitioners publish for such data, on two things: how well it predicts the held-out "
    "{slices} (the reference-free test of the physics) and how well its reconstruction agrees "
    "with the labels that come with the dataset (never shown here). The goal is to beat those "
    "published methods on both. On recorded data χ near 1 may be out of reach; {compare}. Use "
    "the {rounds} experiments: recorded data rarely give up their physics in one or two "
    "revisions."
)
_REAL_COMPARE = {
    "full": (
        "compare models by `chi_holdout` and its per-slice values, the residual structure and "
        "the figures, and keep a mechanism only when it improves the held-out prediction"
    ),
    "misfit_only": (
        "compare models by `chi_fit`, the parameter estimates and the figures, and keep a "
        "mechanism only when the evidence calls for it"
    ),
}


def _holdout_unit(summary: dict[str, Any]) -> str:
    """What the hold-out holds out, in words (``"slices"`` or ``"entries"``)."""
    return "slices" if summary.get("holdout_kind") == "slices" else "entries"


def task_prompt(
    summary: dict[str, Any],
    *,
    max_rounds: int,
    evidence: str = "full",
    images: bool = True,
    budget: str | int | None = None,
    timeout: float | None = None,
) -> str:
    """The first user message: the brief and the conditions of this investigation.

    Args:
        summary: :meth:`nefi.scientist.task.Task.summary`.
        max_rounds: experiments allowed.
        evidence: ``"full"`` or ``"misfit_only"``.
        images: whether figures are shown to the agent.
        budget: the nefi budget of each experiment (default: the task's).
        timeout: wall-clock limit of one experiment in seconds (default 900).
    """
    unknown, data = summary["unknown"], summary["data"]
    extent = f", physical extent {unknown['extent']}" if unknown.get("extent") else ""
    noise = (
        f"known, σ = {data['noise_std']:.4g}"
        if data.get("noise_std") is not None
        else "unknown (estimated from the data)"
    )
    if data.get("noise_model") is not None:
        noise += (
            f"; noise model as stated for this instrument: {noise_label(data['noise_model'])} "
            '(used by NOISE = "auto")'
        )
    observed = (
        "all entries observed"
        if data["observed_fraction"] >= 1.0
        else f"{100 * data['observed_fraction']:.1f} % of the entries observed"
    )
    if evidence == "full":
        shown = "the full evidence"
    else:
        shown = (
            "the fit on the fitted entries only: no hold-out, residual structure, score or "
            "acceptance, and the best model so far is the one whose χ_fit is closest to 1; "
            "screen_residual is not available"
        )
    figures = (
        "on: the evidence includes figures"
        if images
        else "off: work from the printed numbers only and do not open any figure file"
    )
    b = summary["budget"] if budget is None else budget
    limit = DEFAULT_EXPERIMENT_TIMEOUT if timeout is None else float(timeout)
    known = json.dumps(summary["known"], ensure_ascii=False) if summary.get("known") else "none"
    lines = [
        f"# Task: {summary['name']}",
        "",
        summary["brief"].strip(),
        "",
        f"- Unknown: field `{unknown['field_names'][0]}` on a grid of shape "
        f"{tuple(unknown['shape'])}{extent}.",
        f"- Measurement: shape {tuple(data['shape'])}, {data['dtype']}"
        f"{', complex' if data.get('complex') else ''}; {observed}; noise {noise}.",
        f"- Known constants (as stated; a stated value may be wrong and can be bracketed as a "
        f"parameter): {known}",
        f"- Hold-out: {summary['holdout']}.",
        f"- Budget: {max_rounds} experiment{'s' if max_rounds != 1 else ''}; each inversion "
        f"uses the nefi budget {budget_description(b, unknown['shape'])} and has a wall-clock "
        f"limit of {limit:.0f} s. An experiment that fails or exceeds the limit still counts.",
        f"- Evidence: you see {shown}.",
        f"- Figures: {figures}.",
        "",
    ]
    if summary.get("real_data"):
        compare = _REAL_COMPARE["full" if evidence == "full" else "misfit_only"]
        text = _REAL_DATA.format(slices=_holdout_unit(summary), compare=compare, rounds=max_rounds)
        wrapped = textwrap.fill(text, width=96, break_long_words=False, break_on_hyphens=False)
        lines += [wrapped, ""]
    lines.append("Start with inspect_data.")
    return "\n".join(lines)


def status_line(
    used: int,
    max_rounds: int,
    best: str | None,
    score: float | None,
    accepted: bool | None,
    *,
    chi_fit: float | None = None,
    rule: str | None = None,
) -> str:
    """The status appended after tool results: experiments used and the best model so far
    (with its score and acceptance, or with ``chi_fit`` alone for misfit-only evidence) and the
    ``rule`` that chose it."""
    s = f"[status] experiments used: {used} of {max_rounds}"
    if best is None:
        return s
    if score is not None:
        detail = f"score {score:.3f}, {'accepted' if accepted else 'not accepted'}"
    elif chi_fit is not None:
        detail = f"χ_fit {chi_fit:.3f}"
    else:
        return s
    return s + f"; best so far: {best} ({detail}" + (f"; rule: {rule})" if rule else ")")


def finish_request(reason: str, *, polish: bool = False) -> str:
    """The loop's request to end the investigation (one more turn, ``finish`` only; with
    ``polish`` a ``polish_model`` call is accepted in that turn too)."""
    text = (
        f"{FINISH_MARKER} {reason} Call finish now with the model you choose, a summary and the "
        "discovered physics."
    )
    if polish:
        text += (
            " If the chosen model is not polished yet, you may first call polish_model on it "
            "(one experiment); you then get one more turn to finish."
        )
    return text


def polished_reason() -> str:
    return "The chosen model is polished."


def nudge(stop_reason: str | None = None) -> str:
    """Reply to a turn without tool calls."""
    if stop_reason == "max_tokens":
        return (
            "Your reply was cut off at the output limit. Continue more concisely with a tool call."
        )
    return (
        "Continue with a tool call: " + ", ".join(NUDGE_TOOLS) + " (finish ends the investigation)."
    )


def converged_reason() -> str:
    return (
        "The best model is accepted and the last revision changed its score by less than "
        f"{100 * IMPROVEMENT_STOP:.0f} %."
    )


def rounds_reason(max_rounds: int) -> str:
    return f"All {max_rounds} experiments are used."


COMMANDS_SECTION = """\
# Commands

You drive the investigation through `nefi` commands on this run directory. Each tool of the
protocol is one command; every command prints plain text or JSON, never asks questions, and can
be repeated safely (the same input gives the same answer). Exit codes: 0 success, 1 the model
file was rejected or the experiment failed (read the printed errors), 2 the command was refused
(unknown model, no experiments left, session closed, bad arguments).

| tool | command |
|---|---|
| `inspect_data` | `nefi scientist-session-inspect {run}` |
| `propose_model` | `nefi scientist-session-propose {run} MODEL_FILE --note "hypothesis"` |
| `run_experiment` | `nefi scientist-session-experiment {run} v1` |
| `run_experiment(model_ids=[…])` | `nefi scientist-session-experiment {run} v4 v5 v6 --parallel` |
{screen_row}| `polish_model` | `nefi scientist-session-polish {run} v3 [--restarts 2]` |
| `compare_models` | `nefi scientist-session-compare {run}` |
| `finish` | `nefi scientist-session-finish {run} v1 --summary "..." --physics "..."` |

Each experiment has a wall-clock limit of {timeout:.0f} s (`--timeout` can only lower it); an
experiment that fails or is stopped at the limit still uses one of the {rounds} experiments.
Several models in one `experiment` command count as one experiment each and, with
`--parallel`, run concurrently when the GPU has room (the output says how many ran at a
time). A polish is one experiment; the limit of each of its runs grows with its budget (the
defaults are `--budget thorough --restarts 2`), and it can take more than ten minutes: when
your shell tool has a foreground time limit, run the polish command in the background with
its output redirected to a file in the `drafts/` folder of this run directory, and read that
file when the command has ended (other session commands wait while it runs).{screen_note}

{dry_note}

Integrity rules:

- Work only inside this run directory; keep your draft model files and any other scratch
  files (notes, analysis scripts and their outputs) in `{run}/drafts/`. A file that has to
  live in a shared directory (a common `/tmp`) must start with the run's name, `{run_name}_`,
  so that parallel sessions never read or overwrite each other's files.
- Never read files outside it (other than your own scratch files named so), and never look for
  or open `hidden.*` files of the task.
- Never edit nefi, the runner or the session's records (`session.json`, `transcript.jsonl`,
  `evidence/`, `experiments/`, `screens/`, `outcome.json`); the evidence is produced only by
  the experiment, screen and polish commands.
{extra}- Write the hypothesis note (`--note`) before each experiment; keep PARAMS few.
- Use at most {rounds} experiments, then finish.
"""

#: the dry run of `scientist-session-propose`, in a session with it on (True) or off (False)
_DRY_RUN_NOTE = {
    True: (
        "`scientist-session-propose` also runs the model's forward once on the CPU (the dry "
        "run, at most {limit:.0f} s, no experiment used) and rejects a file whose forward "
        "fails, printing what failed; `--no-dry-run` skips it, for a forward that is fast "
        "enough only on the GPU."
    ),
    False: (
        "The dry run of the forward is off in this session: `scientist-session-propose` checks "
        "files statically only, so a forward that fails shows up in its experiment."
    ),
}

_MISFIT_RULE = """\
- This session shows the fit on the fitted entries only. Read the evidence only from the
  printed command output, `notebook.md` and `figures/`; do not read `evidence/`,
  `experiments/` or `outcome.json`: they also hold the withheld evidence, for the benchmark.
"""

_NO_FIGURES_RULE = """\
- Figures are off for this session: do not open any figure file (`*.png`); the figures are
  still written for the record.
"""


def protocol_document(
    summary: dict[str, Any],
    *,
    run_dir: str,
    max_rounds: int,
    evidence: str = "full",
    budget: str | int | None = None,
    images: bool = True,
    timeout: float | None = None,
    dry_run: bool = True,
) -> str:
    """``PROTOCOL.md`` of a run directory: the system prompt, the command mapping for an
    external agent, and the task (with the session's evidence mode, figure setting,
    experiment time limit and whether proposals are dry-run)."""
    head = (
        "# nefi.scientist protocol\n\n"
        f"This run directory (`{run_dir}`) holds one investigation. The protocol below is the "
        "system prompt the API-driven agent receives; an external agent follows it with the "
        "commands in the section after it.\n\n"
    )
    limit = DEFAULT_EXPERIMENT_TIMEOUT if timeout is None else float(timeout)
    extra = (_MISFIT_RULE if evidence == "misfit_only" else "") + (
        "" if images else _NO_FIGURES_RULE
    )
    full = evidence == "full"
    commands = COMMANDS_SECTION.format(
        run=run_dir,
        run_name=Path(run_dir).name or "run",
        rounds=max_rounds,
        timeout=limit,
        extra=extra,
        dry_note=textwrap.fill(
            _DRY_RUN_NOTE[bool(dry_run)].format(limit=min(DRY_RUN_TIMEOUT, limit)),
            width=96,
            break_long_words=False,
            break_on_hyphens=False,
        ),
        screen_row=(
            f"| `screen_residual` | `nefi scientist-session-screen {run_dir} v1 "
            "[--candidates blur,slices]` |\n"
            if full
            else ""
        ),
        screen_note=(
            " A screen uses no experiment and prints a ranking table after its JSON."
            if full
            else " Screening is not available in this session."
        ),
    )
    task = task_prompt(
        summary,
        max_rounds=max_rounds,
        evidence=evidence,
        images=images,
        budget=budget,
        timeout=limit,
    ).replace("Start with inspect_data.", "Start with `nefi scientist-session-inspect`.")
    return head + system_prompt() + "\n" + commands + "\n" + task + "\n"


__all__ = [
    "ATLAS",
    "BLOCK_TABLE",
    "TOOL_NAMES",
    "atlas_text",
    "blocks_table",
    "budget_description",
    "converged_reason",
    "finish_request",
    "nudge",
    "polished_reason",
    "prior_table",
    "protocol_document",
    "rounds_reason",
    "status_line",
    "system_prompt",
    "task_prompt",
]
