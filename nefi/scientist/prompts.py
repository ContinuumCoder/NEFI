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
from typing import Any

from .evidence import ACCEPT_CHI, ACCEPT_STRUCTURE, IMPROVEMENT_STOP
from .llm import FINISH_MARKER
from .model_spec import ALLOWED_IMPORTS, EXAMPLE_SOURCE, MAX_PARAMS, noise_label

TOOL_NAMES = ("inspect_data", "propose_model", "run_experiment", "compare_models", "finish")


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

You work through five tools:

1. `inspect_data` — statistics of the measurement: value range, noise level (known or
   estimated) and how it varies with the signal, spatial correlation, spectrum, thumbnails, and
   for data with more than two axes the mean, std, min and max of every slice along the leading
   axis (`frames`). Call it once, first.
2. `propose_model(source)` — submit a complete model file (below). It is checked without being
   executed and receives an id (`v1`, `v2`, …); fix any reported problem and resubmit.
3. `run_experiment(model_id)` — nefi inverts the measurement with that model while a fixed
   subset of the observed entries is held out of the fit (random entries, or whole slices of
   the data such as projections or frames; the task states which), and returns the evidence
   packet (and figures when they are enabled). Each call uses one experiment of a fixed budget
   — also when the model fails or the inversion exceeds the wall-clock limit of an experiment
   (stated in the task); results are deterministic, so never re-run a model.
4. `compare_models()` — all experiments in a table, best first.
5. `finish(model_id, summary, discovered_physics)` — end the investigation with your chosen
   model. `summary`: what you tested and what the evidence showed, in a few sentences.
   `discovered_physics`: the mechanisms of the chosen model in physical terms, with parameter
   estimates and units (for example "Gaussian PSF, σ = 1.8 px; gain 1.3; offset 0.05").

Work in cycles: hypothesis → model file → experiment → analysis → revision. Before each tool
call, write one or two plain sentences with the hypothesis you are testing or the decision you
took from the last evidence and why; they go into the lab notebook. After every tool round a
status line gives the experiments used and the best model so far with the rule that chose it:
the accepted model with the lowest score, or the lowest score while none is accepted. Call
`finish` when the best model is accepted and a further revision is unlikely to improve it, or
when the experiments are spent. A revision that scores worse counts as no improvement; once the
physics is accepted, do not spend experiments on prior-strength tweaks. After a first
acceptance, one confirmation experiment that tests the remaining untested claim of the brief (a
stated constant, the linearity of the response) is good practice; stop after it unless it
improves the score by more than the stop threshold.

# The model file

```python
{example}
```

Rules, checked before anything runs:

- Imports only from {imports}. No file, network or system access (`open`, `os`, `sys`,
  `subprocess`, `torch.load`, `numpy.save`, …), no `exec`, `eval`, `compile` or `getattr`, no
  private (`_name`) or dunder attributes, no assignments into imported modules.
- `PARAMS`, `PRIOR`, `NOISE`, `REPRESENTATION` and `BUDGET` are literal constants (numbers,
  strings, dicts) assigned once at top level; when omitted they default to `{{}}`,
  `"nonnegative"`, `"auto"`, `"neural"` and, for `BUDGET`, the task budget.
- `forward(x, p)`: `x` is the unknown field, a tensor with the task's unknown shape; `p` maps
  each parameter name to a 0-d tensor in natural units. Return the predicted measurement with
  exactly the data's shape (complex outputs are compared as real and imaginary parts). Use
  differentiable torch operations end to end (no `.item()`, `.numpy()`, `.detach()`, `argmax`,
  rounding), create tensors with `device=x.device, dtype=x.dtype`, and combine the values of
  `p` with torch functions (not `math`), or they cannot be estimated. The forward is called
  thousands of times on the native grid: keep it vectorized and fast.
- `PARAMS`: at most {max_params} entries `{{"init": v0, "min": lo, "max": hi, "log": bool}}`.
  Bounds are required and finite; use `"log": True` (with `min > 0`) for scale-like quantities
  such as widths, gains and rates. Each parameter is optimized through a sigmoid on its box,
  jointly with the field, so it never leaves `[min, max]`.
- The file cannot read anything: write the constants of the brief (pixel sizes, wavelengths,
  angles, distances) into it. The stated constants of a brief may be wrong: a suspect one can
  be bracketed as a parameter around the stated value and estimated.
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

`NOISE` — the data term. `"auto"`: Gaussian, σ known or estimated from the data, stopping at
the noise floor (RMSE ≤ σ); `"gaussian"` is the same least-squares term (an experiment always
has σ, so it stops at the noise floor too). `"poisson"`: Poisson likelihood for counts,
stopping at the Poisson noise floor (a mean deviance of 1 per fitted entry); predictions must
stay positive (non-negative prior, positive offset). `"robust"`: Huber loss for outliers,
without a noise-floor stop. A number: a known σ. The noise-floor stops are checked only once
the annealing of the field has finished. When the task states a noise model, `"auto"` uses it.

Signal-dependent noise is a dict of fixed numbers: `{{"kind": "affine", "a": a, "b": b}}` means
σ = a + b·|prediction| per entry, and `{{"kind": "poisson_gaussian", "gain": g, "read": r}}`
means σ² = g·max(prediction, 0) + r² (shot noise of g data units per detected quantum plus a
read noise r). The data term is then the weighted least squares mean((y − prediction)² / σ²)
with σ per entry taken from the data during the fit; every χ of the evidence uses σ of the
final prediction, and the fit stops at a mean (residual / σ)² of 1 per fitted entry. A single
global σ overestimates χ when the noise grows with the signal (and gives the quiet entries too
little weight): read a and b (or g and r) off the noise levels of `inspect_data`
(`noise.by_level`) rather than tuning them, and compare the evidence's `sigma` with
`sigma_data`, the data's own noise estimate that every model shares.

`REPRESENTATION` — `"neural"` (coordinate MLP with annealed Fourier features; the default and
the strongest prior), `"hash"` (multiresolution hash grid; sharp or fine detail), `"grid"` (one
value per grid point; the weakest prior), `"lowrank"` (sums of separable products; large,
nearly separable fields).

`BUDGET` (optional) — `"quick"`, `"default"`, `"thorough"` or a number of steps; it can only
lower the task budget. Leave it out to use the task budget; `"quick"` makes a cheap screening
run.

# Reading the evidence

- `chi_fit`, `chi_holdout`: RMSE / σ on the fitted and on the held-out entries (held-out
  entries are never fitted). σ is known or estimated from the data (estimates are typically
  within ±20 %); with `NOISE = "poisson"` every entry has its own σ = sqrt(prediction), with a
  signal-dependent `NOISE` dict the σ of the prediction under it. χ ≈ 1: the data are
  explained down to the noise; χ ≫ 1: physics is missing or wrong; χ < 0.8: noise is being
  fitted. A `chi_holdout` well above `chi_fit` means the field memorizes noise or stands in for
  missing physics: a correct forward model predicts held-out entries as well as fitted ones.
  When whole slices are held out, `chi_holdout` measures how well the model predicts slices
  it never saw, and `chi_by_slice` gives χ per slice along that axis (every held-out slice;
  the fitted ones, or their range and the worst three): unseen slices predicted as well as the
  fitted ones are the strongest evidence for the physics, and a few bad slices point to an
  effect that differs between slices.
- `sigma`, `sigma_source`, `sigma_data`: the σ of the χ values and where it comes from, and the
  noise level of the data themselves (the same for every model).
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
  background, boundary conditions, wrong constants in the brief.
- Test the literal model of the brief first, then add one mechanism at a time and let the
  evidence decide.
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
    signal-dependent noise; try `NOISE = "poisson"` for counts, else an `affine` or
    `poisson_gaussian` `NOISE` dict read off `noise.by_level`.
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
"""


@functools.lru_cache(maxsize=1)
def system_prompt() -> str:
    """The static system prompt (protocol, model-file contract, nefi cheat sheet, guidance)."""
    return _SYSTEM.format(
        example=EXAMPLE_SOURCE.rstrip(),
        imports=", ".join(f"`{m}`" for m in ALLOWED_IMPORTS),
        max_params=MAX_PARAMS,
        priors=prior_table(),
        lo=ACCEPT_CHI[0],
        hi=ACCEPT_CHI[1],
        smax=ACCEPT_STRUCTURE,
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
            "acceptance, and the best model so far is the one whose χ_fit is closest to 1"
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


def finish_request(reason: str) -> str:
    """The loop's request to end the investigation (one more turn, ``finish`` only)."""
    return (
        f"{FINISH_MARKER} {reason} Call finish now with the model you choose, a summary and the "
        "discovered physics."
    )


def nudge(stop_reason: str | None = None) -> str:
    """Reply to a turn without tool calls."""
    if stop_reason == "max_tokens":
        return (
            "Your reply was cut off at the output limit. Continue more concisely with a tool call."
        )
    return (
        "Continue with a tool call: " + ", ".join(TOOL_NAMES[1:]) + " (finish ends the "
        "investigation)."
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
| `compare_models` | `nefi scientist-session-compare {run}` |
| `finish` | `nefi scientist-session-finish {run} v1 --summary "..." --physics "..."` |

Each experiment has a wall-clock limit of {timeout:.0f} s (`--timeout` can only lower it); an
experiment that fails or is stopped at the limit still uses one of the {rounds} experiments.

Integrity rules:

- Work only inside this run directory; keep your draft model files in `{run}/drafts/`.
- Never read files outside it, and never look for or open `hidden.*` files of the task.
- Never edit nefi, the runner or the session's records (`session.json`, `transcript.jsonl`,
  `evidence/`, `experiments/`, `outcome.json`); the evidence is produced only by the experiment
  command.
{extra}- Write the hypothesis note (`--note`) before each experiment; keep PARAMS few.
- Use at most {rounds} experiments, then finish.
"""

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
) -> str:
    """``PROTOCOL.md`` of a run directory: the system prompt, the command mapping for an
    external agent, and the task (with the session's evidence mode, figure setting and
    experiment time limit)."""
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
    commands = COMMANDS_SECTION.format(run=run_dir, rounds=max_rounds, timeout=limit, extra=extra)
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
    "TOOL_NAMES",
    "budget_description",
    "converged_reason",
    "finish_request",
    "nudge",
    "prior_table",
    "protocol_document",
    "rounds_reason",
    "status_line",
    "system_prompt",
    "task_prompt",
]
