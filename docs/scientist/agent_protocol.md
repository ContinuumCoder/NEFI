---
description: The step-by-step protocol a coding agent follows to discover a forward model with nefi through the scientist-session commands — commands, output fields, acceptance rule and integrity rules.
---

# External-agent protocol

This page is the protocol for a coding agent — or a person — who investigates a
[nefi.scientist](../scientist.md) task from a shell instead of through an API. Hand it to your
own agent together with a task directory: it describes every command, what each output field
means, when to stop, and the rules that keep the result trustworthy. The commands produce the
same run directory, evidence and notebook as the API-driven loop, so both are evaluated the same
way.

## The commands

| step | command | exit codes |
|---|---|---|
| start | `nefi scientist-session-init TASK_DIR --out RUN_DIR [--rounds N] [--budget B] [--seed S] [--evidence full\|misfit_only] [--no-images] [--timeout S] [--agent-model NAME] [--no-dry-run]` | 0, 2 |
| inspect | `nefi scientist-session-inspect RUN_DIR` | 0 |
| propose | `nefi scientist-session-propose RUN_DIR MODEL_FILE --note "hypothesis in one paragraph" [--no-dry-run]` | 0, 1 rejected, 2 |
| experiment | `nefi scientist-session-experiment RUN_DIR v{k} [v{l} v{m}] [--parallel] [--timeout S]` | 0, 1 a model failed, 2 |
| screen | `nefi scientist-session-screen RUN_DIR v{k} [--candidates blur,slices,…]` (full evidence only) | 0, 2 |
| polish | `nefi scientist-session-polish RUN_DIR v{k} [--budget thorough] [--restarts 2] [--timeout S] [--sequential]` | 0, 1 every run failed, 2 |
| compare | `nefi scientist-session-compare RUN_DIR` | 0 |
| finish | `nefi scientist-session-finish RUN_DIR v{k} --summary "…" --physics "…" [--agent-model NAME]` | 0, 2 |

Every command prints plain JSON on stdout (`compare` and `screen` add a markdown table after the
JSON), never prompts, never uses colour, and is safe to repeat: initializing an existing session
with the same settings reports `"status": "exists"`, proposing an identical file returns its
existing id, running a model again returns its stored evidence, screening or polishing again
returns the stored result, and finishing again with the same arguments returns the same outcome.
Exit code 2 means the command was refused (unknown model, no experiments left, closed session,
bad arguments) and the reason is printed on stderr. The commands can be run over ssh on the
machine that holds the run directory; experiments use its GPU when one is available. Set
`NEFI_CLI=argparse` for plain-text help and usage messages.

The session's settings come from `scientist-session-init` and are stated in `PROTOCOL.md`:
`--timeout` is the wall-clock limit of every experiment (default 900 s; the `--timeout` of an
experiment can only lower it), `--evidence misfit_only` withholds the hold-out, the residual
structure, the score and the acceptance, and `--no-images` means the agent works from the
printed numbers without opening any figure.

## Step by step

**0 · Start and read the protocol.** `scientist-session-init` copies the public task files into
`RUN_DIR/task/` (never the hidden truth) and writes `RUN_DIR/PROTOCOL.md`: the instructions,
the model-file contract, the nefi cheat sheet (prior DSL, noise models, representations,
budgets), how to read the evidence, and the brief of the task with its constants, hold-out,
budget, experiment time limit, evidence mode and whether figures are on. Read it completely
before anything else.

**1 · Inspect.** `scientist-session-inspect` prints the data statistics and writes thumbnails
(`figures/data_image.png`, `data_histogram.png`, `data_spectrum.png`; data with more than two
axes are shown as their first, middle and last slice). Note the noise level, how it varies with
the signal (`noise.by_level`), whether the values are counts, how smooth the data are, and for
multi-frame data how the slices differ (`frames`).

**2 · Hypothesize.** List the candidate mechanisms the brief may have left out — blur or
point-spread function, gain and offset, saturation or another nonlinearity, the noise model,
geometry or propagation distance, background, boundary conditions, wrong constants (a stated
constant can be bracketed as a parameter around its value); the [mechanism atlas](#mechanism-atlas)
lists the standard non-idealities of common instruments. Start with the literal model of the
brief. Write the model file in `RUN_DIR/drafts/` (the contract is in `PROTOCOL.md`; one
mechanism per revision; few parameters with physical brackets). Operators, kernels and constant
tensors can be built once at module level — a nefi operator the brief names is called exactly as
the brief shows — and `try`/`except` is allowed. The tested building blocks of
`nefi.scientist.mechanisms` ([below](#mechanism-blocks)) can be imported. A revision that adds a
mechanism to `v3` can declare `WARM_START = "v3"`: it then starts from v3's stored solution (its
field, when the file's `REPRESENTATION` and `PRIOR` reproduce it, and the `PARAMS` of the same
name) and continues without re-annealing, so the comparison tests the mechanism rather than a
new optimization path. A source that stopped at the noise floor (`run.stop` ends in
`discrepancy`) is a poor start: its field is kept as it is whenever the revision meets the
floor at once, so the revision cannot move it — warm start from an earlier model that stopped
above the floor, or start cold.

**3 · Propose.** `scientist-session-propose RUN_DIR drafts/m1.py --note "…"` checks the file
statically, then runs its forward once in the sandbox — the dry run, on the CPU, at most 120 s,
no experiment used: `PARAMS` at their `init` values and the field constant at the start value of
its `PRIOR` (1 for `nonnegative`, `positive` and `sparse`, a stated `init`, the midpoint of
`bounded` or `binary`, 0 for `unconstrained`) — and registers it as the next `v{k}` (a copy goes
to `models/`). On exit code 1 the printed `errors` list the problems with line numbers, or what
the dry run found: the traceback of an exception in the module-level code or in `forward`, an
output that does not have the data's shape, NaN or infinite values (an exp that underflows to 0
followed by a log gives −ln 0 = inf: write −ln(exp(−a)) as a, or clamp the argument), or an
output that does not depend differentiably on `x`; fix the draft and propose again.
`--no-dry-run` skips the dry run, for a forward that is fast enough only on the GPU.

**4 · Experiment.** `scientist-session-experiment RUN_DIR v{k}` inverts the data with the model
in a sandbox (held-out entries never enter the fit) and prints the evidence packet with the
paths of its figures. Each call uses one of the `--rounds` experiments, also when the model fails
or the inversion is stopped at the wall-clock limit. The hold-out is stated in `PROTOCOL.md`:
random entries (10 % on the simulated tasks) or whole slices of the data — every 6th projection
of a CT scan, three of the twelve frames of a thermography movie on the real tasks — and then
`chi_holdout` measures how well the model predicts projections or frames the fit never saw.
Up to three models can run in one call — `scientist-session-experiment RUN_DIR v4 v5 v6
--parallel` — each counting as one experiment; with `--parallel` they run concurrently, as many
at a time as the free GPU memory holds (a busy GPU falls back to one at a time; `batch` in the
output says how many ran together and why). Use it when two or three mechanisms remain
plausible: one model per mechanism, each the current best plus that mechanism with
`WARM_START` from it. A call that asks for more experiments than are left, or whose `WARM_START`
source has not run (or runs in the same call), is refused as a whole.

**5 · Screen.** `scientist-session-screen RUN_DIR v{k}` uses no experiment: it fits candidate
corrections to the stored residual of a model that was run — by linear least squares with the
field held fixed — and prints, for each candidate, the share of the misfit it would remove on the
fitted and on the held-out entries, the χ the corrected prediction would reach and the fitted
coefficients in natural units, best first (output fields [below](#screen-output)). The held-out
share, with coefficients fitted without those entries, is the honest number; the ranking
subtracts its noise, which grows with the number of coefficients, so a flexible family (a gain
per slice) has to beat a simple one by more than it could by chance. A screen is evidence, not a
model: the field of a real experiment can absorb part of a mechanism, so take the ranking as a
shortlist, use the coefficients as starting values and brackets, and let an experiment decide.
`--candidates` selects families by name or prefix. Not available with `--evidence misfit_only`.

**6 · Analyze and decide.** Read the packet and the figures:

- **accepted** — `0.8 ≤ chi_holdout ≤ 1.25` and `residual.structure_score < 0.15`;
- **score** — `|ln chi_holdout| + 0.5 · structure_score + 0.02 · n_params`, lower is better;
- **best model** — the accepted model with the lowest score, or the lowest score while none is
  accepted; the `status` line names it and the rule that chose it;
- **stop** when the best model is accepted and the last revision improved the best score by no
  more than 2 % (a worse score counts as no improvement), or when the experiments are spent;
  otherwise revise (back to step 2) with the residual signatures below and the screen. Once the
  physics is accepted, do not spend experiments on prior-strength tweaks.

**7 · Polish.** The optimizer stops where its budget ends, not where the physics does. With an
experiment left, `scientist-session-polish RUN_DIR v{k}` reruns the chosen model with a longer
budget (`--budget`, default `thorough`; a `BUDGET` of the model file does not apply, and the
wall-clock limit of each run grows with the budget) from the session seed and `--restarts`
further seeds (default 2). The first run keeps the model's `WARM_START`; the restarts start cold,
so the spread of their estimates measures how much they depend on the optimization path. It
counts as one experiment and prints the best run's evidence with `polish`: every run, the mean,
standard deviation, minimum and maximum of each nuisance estimate, and the evidence before
polishing. From then on the best run is the model's evidence — `compare`, the status lines and
`finish` use it. Quote the estimates with their spread in `--physics`. Each run's `stop` says
how it ended; a run that stopped early (`early_stop`, the patience of the `thorough` budget)
returns to the best state it measured. A polish can take more than ten minutes: when your shell
tool has a foreground time limit, run it in the background with its output redirected to a file
in `RUN_DIR/drafts/`, and read that file when the command has ended (other session commands
wait while it runs).

**8 · Finish.** `scientist-session-finish RUN_DIR v{k} --summary "…" --physics "…"` closes the
session and writes `outcome.json`. `--summary`: what was tested and what the evidence showed;
`--physics`: the mechanisms of the chosen model with parameter values and units ("Gaussian PSF,
σ = 1.8 ± 0.05 px; offset 0.05"). Choose the best model unless a simpler one is as good.

## Output fields

`scientist-session-inspect`:

| field | meaning |
|---|---|
| `unknown`, `data`, `known`, `holdout`, `budget`, `experiments` | the task: grid of the unknown, measurement shape and observed fraction, constants of the brief, hold-out, nefi budget per experiment, experiments allowed and used |
| `values` | range, mean, std, percentiles, fractions negative / zero, `integer_valued` (counts) |
| `noise` | `known_sigma` or `estimated_sigma` (with the `estimator`), `snr`, `by_level` (σ in bins of the local signal level; a rising σ points to Poisson noise), `by_level_fits` (the `affine` and `poisson_gaussian` `NOISE` dicts fitted to `by_level` by least squares, ready to paste) |
| `structure` | lag-1 autocorrelation per axis and low-frequency fraction of the data |
| `frames` | data with more than two axes only: `mean`, `std`, `min`, `max` of every slice along the leading axis (`axis`, `n`) |
| `figures` | paths of the thumbnails |

`scientist-session-propose`: on success `model_id`, `hypothesis` (the docstring), `params`,
`prior`, `noise`, `representation`, `budget`, `n_params`, `warnings`, `file`; on rejection
`errors`; with the dry run also `dry_run` (`ok`, `field_level` and `level_source`: the constant
field, `output_shape`, `output_range`, `forward_seconds`, or `timed_out`; `seconds`).

`scientist-session-experiment` (the evidence packet):

| field | meaning |
|---|---|
| `ok`, `error` | whether the inversion ran; the error with the model-file lines of the traceback otherwise |
| `verdict` | one line: noise-floor band of χ, over-fitting, residual structure, parameters at bounds, acceptance |
| `sigma`, `sigma_source`, `noise_model`, `noise_params` | the noise level used for χ: `known`, `estimated (…)`, per-entry Poisson σ, or the per-entry σ of a signal-dependent `NOISE` dict at the prediction (then `sigma` is its RMS over the fitted entries and `noise_params` its numbers) |
| `sigma_data` | the noise level of the data themselves (known, or estimated from all observed entries): the same for every model, for comparison with `sigma` |
| `chi_fit`, `chi_holdout`, `rmse_fit`, `rmse_holdout`, `n_fit`, `n_holdout` | misfit on fitted and held-out entries |
| `chi_by_slice` | with a hold-out of whole slices: χ of every held-out slice (`held_out`, by index) and of the fitted slices (all of them up to 24, else `min` / `median` / `max` and the three `worst`); the verdict names the worst held-out slice |
| `residual` | `mean`, `std`, `skew`, `kurtosis`, `frac_beyond_3sigma`, `lag1_autocorr`, `low_freq_fraction` / `low_freq_white` / `low_freq_excess`, `corr_with_prediction`, `variance_trend`, `edge_ratio`, `by_prediction`, `structure_score` |
| `score`, `accepted` | selection score and acceptance |
| `params`, `params_at_bound`, `param_sensitivity`, `n_params` | nuisance estimates (natural units); the ones within 5 % of a bracket edge, measured in the parameter's own coordinate (log space for `log: true`); the relative misfit change for a relative ±10 % change with the field fixed (not meaningful for parameters near zero); count |
| `field`, `run` | reconstruction statistics; steps, stop reasons (`discrepancy`: the noise floor, RMSE ≤ σ, a mean Poisson deviance ≤ 1 or a mean (residual / σ)² ≤ 1 per fitted entry; `early_stop`: no lower data loss within the patience, and the stage returned to the best state it measured, which `decisions.early_stop` names), time, device, data-loss curve, nefi's decisions |
| `figures`, `status` | `panel`, `residual_spectrum`, `fit_curve` (paths); experiments used and the best model so far with the rule that chose it |

Figures for data with more than two axes show up to three rows, the first, middle and last
slice along the leading axis. For `NOISE = "poisson"` the fit curve is the mean Poisson deviance
per fitted entry, whose noise floor is 1.

With `--evidence misfit_only` the session withholds the hold-out, the residual structure, the
score and the acceptance everywhere the agent looks: the printed packets, `compare` and `finish`,
the status lines, `notebook.md`, `transcript.jsonl` and `session.json` hold only the fit on the
fitted entries, and `figures/` holds only the data thumbnails and `v{k}_panel_misfit.png`
(data | prediction | reconstruction). The best model is then the one whose `chi_fit` is closest
to 1 (`|ln chi_fit| + 0.02 · n_params`). The full evidence is still computed and stored for the
benchmark — in `evidence/v{k}.json`, `evidence/figures_full/`, `experiments/` and
`outcome.json`, which the agent does not read.

With several models, `scientist-session-experiment` prints `experiments` (one packet per model,
in the order given), `batch` (`models`, `slots`: how many ran at a time, `reason`, `seconds`:
wall-clock time of the call) and `status`.

### Screen output

| field | meaning |
|---|---|
| `baseline` | `n_fit`, `n_holdout`, `chi_fit`, `chi_holdout` of the stored residual (the experiment's noise model), `max_removable_fit` / `max_removable_holdout` (`1 − 1/χ²`: the share above the noise), `shape`, `image_axes`, `slice_axis` |
| `best`, `verdict` | the top candidate when it removes more than 1 % of the held-out misfit beyond its noise (else `null`), and one line with the next ones |
| `candidates` | best first: `name`, `description`, `n_coef`, `removed_fit`, `removed_holdout` (coefficients fitted without the held-out entries: the honest number), `holdout_se` (its noise), `chance` (`n_coef / n_fit`, what fitting white noise removes), `chi_fit_after`, `chi_holdout_after`, `share_of_excess` (share of the removable held-out misfit), `summary` (the fit in words), `coefficients` (natural units), `detail` (width grids, the matching block) |
| `ranking`, `caution`, `skipped` | the ranking rule, the reminder that a screen is evidence and not a model, candidates that did not apply |
| `warning` | only when the fitted residual is near the noise level but the held-out one is not: the field has absorbed the missing physics on the fitted entries, so the screen under-states it (typically a missing blur); trust the χ_fit / χ_holdout gap and screen a model with a band-limiting mechanism |

| candidate | correction of the prediction (every one includes a global offset) |
|---|---|
| `gain_offset` | `g·prediction + o` |
| `poly2`, `poly3` | a response polynomial; coefficients for `affine_response(bounded_polynomial(y, poly, order, scale), gain, offset)` |
| `slices_axis{a}` | a gain and an offset per slice along axis `a` (per projection, frame, row, detector bin); slices without signal get an offset only, held-out slices interpolated values |
| `drift_poly`, `drift_fourier` | gain and offset drifting along the slice axis (Legendre degree 3, or cos/sin orders 1–2); coefficients in the basis of `per_slice_drift` |
| `blur`, `blur_last` | `α·(G_σ ∗ prediction − prediction)` over the image axes, or along the last axis, for σ = 0.5 … 3 px; `sigma_equivalent_px` = σ·√α. A negative α is sharpening, an unsharp mask (`sharpening: true`, `sigma_equivalent_px` = −σ·√\|α\|, "sharpening (negative blur) by …"): the data are sharper than the prediction |
| `scatter` | `amplitude·(G_w ∗ prediction)` with w = 1/16, 1/8, 1/4 of the image |
| `offset_surface`, `gain_surface` | an additive, or multiplicative, degree-2 surface over the image axes |
| `shift`, `shift_drift` | a sub-pixel shift along each image axis (first order; positive moves the prediction towards higher indices), constant or drifting with the slice index |
| `lag` | a fraction of the previous slices (decay 0.5 … 4 slices) carried into each slice |
| `support_hull`, `support_rows`, `support_radius` | the prediction outside the object (convex hull in the image plane, extent along each line of the last axis, or a band around the centre of the last axis — for projections a disc around the rotation centre, `radius_px`) rescaled: `scale_outside` ≈ 0 means the data see nothing there |
| `beer_lambert` | an exponential (`dark + I0·exp(rate·prediction)`) or logarithmic (`a + b·log(prediction − dark)`) map between prediction and data |

### Polish output

The best run's packet (as for an experiment) plus `polish`: `budget`, `budget_steps`,
`restarts`, `seeds`, `warm_start_first_run`, `runs` (seed, `ok`, `chi_fit`, `chi_holdout`,
`score`, `accepted`, `params`, `steps`, `stop` — the stop reasons of its stages, "(best state
restored)" after an early stop — `seconds`), `n_ok`, `best_seed` and the `rule` that chose
it, `params_mean`, `params_std` (the uncertainty), `params_min`, `params_max`,
`chi_holdout_mean` / `chi_holdout_std`, `before` (the model's evidence before polishing) and
`parallel` (how many runs ran at a time, and why). With `--evidence misfit_only` the hold-out
χ, score and acceptance are left out here too.

`scientist-session-compare`: `models` (rows best first; a polished model appears once, with its
polished evidence, `polished: true` and `params_std`), `best`, `best_rule`, `best_params`,
`ranking`, `experiments_used`, `experiments_left`. `scientist-session-finish`: the outcome
summary — chosen and best model with the rule that chose it, parameters (with `params_std` when
the model was polished; and, with full evidence, acceptance, score, χ_holdout and structure),
experiments, `agent_seconds` (first command to finish), `active_seconds` (wall-clock time of the
experiments; a call that ran several models counts once), `seconds` (since `session-init`), the
path of `outcome.json` and of the notebook.

## Residual signatures

| what the evidence shows | likely missing |
|---|---|
| smooth residual: high `low_freq_fraction`, large `lag1_autocorr`, excess at low frequency in `residual_spectrum` | a smooth effect: background, uneven illumination, boundary condition |
| residual correlated with the prediction, a trend across `by_prediction`, a curved data-versus-prediction scatter | a gain or a nonlinearity (saturation, exponential attenuation) |
| residual concentrated on edges: `edge_ratio` ≫ 1, dipoles along edges in `panel` | blur, defocus, geometry or distance |
| constant bias: `mean` ≠ 0 in every quintile | an offset or background |
| residual magnitude growing with the signal: `variance_trend` > 0, rising rms in `by_prediction`, σ rising in `noise.by_level` | Poisson or signal-dependent noise (`NOISE = "poisson"` for counts, else an `affine` or `poisson_gaussian` `NOISE` dict) |
| a few held-out slices with a much larger χ than the rest (`chi_by_slice`) | an effect that differs between slices |
| `chi_holdout` well above `chi_fit` | the field memorizes noise or stands in for missing physics |

Mind the degeneracies: a global gain on a linear model trades off against the amplitude of the
field unless the prior fixes the scale, and an offset trades off against a constant field. Start
blur widths in the upper part of their bracket: a field can imitate a blur that is too narrow
but not one that is too wide. For the same reason a fitted blur width can settle below the true
one with an equally good score when the prior leaves the field's levels free; replace a stated,
measured width only when the evidence rejects it by more than the noise of `chi_holdout`.

Three more rules of thumb. A white residual does not mean the physics is right: without a
band-limiting mechanism such as a blur, a free field fits the noise at every frequency, so a
missing blur on smooth data shows up as `chi_fit` < 0.8 together with `chi_holdout` > 1.25
rather than as residual structure. `param_sensitivity` is computed with the field fixed and
cannot see a trade-off with the field, and for a parameter near zero its ±10 % step vanishes;
`field.min` is the check for an offset-versus-floor degeneracy (a reconstruction floor well
above zero on a dark background means the offset belongs to the instrument). With a few hundred
held-out entries the standard error of `chi_holdout` is about 5 %, so score differences below
that are ties: prefer the simpler model. The padding of a convolution or propagation is part of
the hypothesis, and prior strengths are relative numbers, e.g. `piecewise_constant(tv=0.03)` is
three times the default.

The default TV strength (0.01) can be far too strong for recorded data. When the screen asks for
sharpening (a negative blur) and the reconstruction looks cartoon-like (flat patches, lost
texture), the prior is smoothing away what the data resolve: scan the TV strength early —
weaker (`piecewise_constant(tv=0.003)`, `tv=0.001`) and none — in one parallel call, before
adding instrument mechanisms.

## Noise models

`NOISE = "auto"` (or `"gaussian"`) weights every entry by one σ: known, or estimated from the
data. A single global σ overestimates χ when the noise grows with the signal, and it gives the
quiet entries too little weight. A model file can then declare a signal-dependent noise model as
a dict of fixed numbers:

| `NOISE` | σ per entry |
|---|---|
| `{"kind": "affine", "a": a, "b": b}` | a + b·\|prediction\| |
| `{"kind": "poisson_gaussian", "gain": g, "read": r}` | `sqrt(g·max(prediction, 0) + r²)` (shot noise of `g` data units per detected quantum plus a read noise `r`) |

The fit is then the weighted least squares `mean((data − prediction)² / σ²)` with σ taken from
the data (the prediction is not known yet), it stops at a mean `(residual / σ)²` of 1 per
fitted entry, and every χ of the evidence uses σ of the final prediction. Read the numbers off
`noise.by_level` of `scientist-session-inspect` rather than tuning them, and compare the
evidence's `sigma` with `sigma_data`, the data's own estimate. When the task states the noise
model of its instrument, `PROTOCOL.md` says so and `NOISE = "auto"` uses it. The benchmark scores
every model's prediction of the held-out entries with the same data-derived σ, so declaring a
larger σ lowers the χ you see but not the score.

A `NOISE` dict changes the balance between the data term and the prior, not only the weighting
of the entries: the same `PRIOR` regularizes differently under it, so judge a revision that
changes `NOISE` like one that changes the prior strength, and rescan the strength when the
reconstruction changes character.

nefi's σ estimate (`sigma_data`) can be inflated on structured data — projections, fringes,
sharp edges — and the noise-floor stop then ends every fit early. When `sigma_data` looks large
against `noise.by_level` at its lowest level, or against the scatter of a region where nothing
is measured (the air around a CT object), give that number as `NOISE` (a float σ): the fit then
runs down to the real noise. χ in the evidence stays relative to `sigma_data`, the same for
every model, so χ_fit then falls below 1 by the ratio of the two; compare models by
`chi_holdout` and `chi_by_slice`.

## Mechanism blocks

`nefi.scientist.mechanisms` holds tested building blocks a model file may import (`from
nefi.scientist.mechanisms import separable_gaussian_blur, affine_response`, or `import
nefi.scientist.mechanisms as mech`; nothing else of `nefi.scientist` is importable). All are
differentiable torch functions whose parameters may be numbers or the 0-d tensors of `p`.

| block | what it models | parameters |
|---|---|---|
| `affine_response(y, gain, offset)` | detector gain and dark level: `gain·y + offset` | gain per unit of signal, offset in data units (numbers or maps) |
| `bounded_polynomial(y, coeffs, order, scale)` | smooth nonlinear response `y + scale·Σ c_k (y/scale)^k`, k = 2 … order, with y/scale clipped to ±2 | dimensionless `c_k`; `scale` a fixed signal level |
| `per_slice_drift(y, coeffs, axis=0, basis="poly", mode="gain")` | slow drift along projections or frames: `y·(1 + Σ c_k φ_k(s))`, or `y + Σ c_k φ_k(s)` with `mode="offset"` | `φ_k` Legendre polynomials (`"poly"`) or cos/sin pairs over the record (`"fourier"`) |
| `separable_gaussian_blur(x, sigma, padding="replicate", axes=None)` | Gaussian PSF, detector or focal-spot blur | `sigma` in pixels, one or one per axis |
| `scatter_kernel(y, amplitude, width, axes=None)` | scatter, glare: `y + amplitude·(G_width ∗ y)` | amplitude (a fraction), width in pixels |
| `support_mask(x, radius_or_mask, axes=None, soft=0.0)` | the unknown vanishes outside a disc around the grid centre, or a mask | radius in pixels |
| `saturation(y, level, knee)` | soft clipping at the full-well or ADC level | data units |
| `beer_lambert(path, I0, dark=0.0)` | transmission `dark + I0·exp(−path)` | data units |
| `affine_noise`, `poisson_gaussian_noise`, `*_from_levels` | σ per entry of the `NOISE` dicts, and their numbers read off `noise.by_level` | as in `NOISE` |

## Mechanism atlas

The standard non-idealities of common instrument families, the signature each leaves in the
evidence of a model that lacks it, the screening candidates that test it and the block or
parameter that models it. It says what to test, not what a given instrument has; `PROTOCOL.md`
carries the same atlas.

X-ray CT (projections × detector bins):

| mechanism | signature | screen | model with |
|---|---|---|---|
| raw intensities, not line integrals | strongly curved data against prediction; misfit largest in the object's shadow | `beer_lambert` | `beer_lambert` |
| detector response: dark level, gain, flat field | bias in the air region; slope or curvature against the prediction | `gain_offset`, `poly2`, `gain_surface` | `affine_response` |
| source output drift, steps between projections | χ by slice trends or jumps over the projections; a per-projection bias in the air region | `slices_axis0`, `drift_poly`, `drift_fourier` | `per_slice_drift` |
| beam hardening | cupping: residual growing with the path length | `poly2`, `poly3` | `bounded_polynomial` on the line integrals |
| scatter | smooth halo inside and around the shadow | `scatter`, `offset_surface` | `scatter_kernel` on the intensities |
| centre of rotation, detector shift or tilt, angles | antisymmetric residual at the object's edges along the detector; sinusoidal over a turn | `shift`, `shift_drift` | geometry parameters of the projector |
| afterglow, detector lag | the residual follows the previous projection | `lag` | a fraction of the previous projection |
| detector pixel gain or offset (rings) | stripes at fixed detector bins | `slices_axis1` | a per-bin gain or offset |
| focal spot and detector blur | edge dipoles along the detector | `blur_last` | `separable_gaussian_blur` along the detector |
| excess sharpness along the detector (projector footprint, binning, export processing) | the screen's `blur_last` candidate fits a NEGATIVE blur; residual hatching along the traces | `blur_last` | an unsharp mask along the detector (`separable_gaussian_blur` with a negative weight) or sub-ray averaging over the bin |
| attenuation outside the object | predicted structure where the rays miss the object | `support_radius`, `support_rows`, `support_hull` | `support_mask` |

Optical and fluorescence cameras:

| mechanism | signature | screen | model with |
|---|---|---|---|
| point-spread function, defocus | edge dipoles; `chi_fit` < 0.8 with `chi_holdout` > 1.25 on smooth data | `blur` | `separable_gaussian_blur` |
| gain and offset (dark level) | constant bias; slope against the prediction | `gain_offset` | `affine_response` |
| fixed pattern, row or column noise | stripes, the same in every frame | `slices_axis…`, `offset_surface` | an offset map |
| uneven illumination, vignetting | smooth multiplicative trend | `gain_surface` | a gain map |
| background, stray light, glare | smooth additive trend; bias in dark regions | `offset_surface`, `scatter` | `scatter_kernel`, an offset map |
| saturation | flattening at the top of data against prediction | `poly3` | `saturation` |
| photon and read noise | `variance_trend` > 0; σ rising in `noise.by_level` | — | a `NOISE` dict (`noise.by_level_fits`) |

Thermography:

| mechanism | signature | screen | model with |
|---|---|---|---|
| camera gain, offset and fixed pattern | the same pattern in every frame | `offset_surface`, `slices_axis0` | `affine_response` with maps |
| emissivity or responsivity map | a pattern that scales with the signal | `gain_surface` | a gain map |
| non-uniform heating (flash, lamp) | a multiplicative pattern strongest in the early frames | `gain_surface` | an amplitude map of the initial heating |
| pulse duration and timing | the first frames off while the later ones fit | `slices_axis0`, `drift_poly` | a finite pulse or a time offset |
| convection and radiation losses | late frames systematically too warm or too cold | `drift_poly`, `slices_axis0` | a face loss (Robin) coefficient |
| lateral boundaries | residual concentrated at the window edges | `offset_surface`, `support_hull` | the in-plane boundary conditions |
| reflections | a static additive pattern | `offset_surface` | an offset map |
| early transient of a thin surface layer | only the first frame misfits | `slices_axis0` | finer depth resolution near the surface |

In-line holography and spin-defect (NV) sensing:

| mechanism | signature | screen | model with |
|---|---|---|---|
| propagation distance | fringes mismatched around edges | `blur`, `shift` | the distance as a parameter |
| wavelength or pixel pitch | fringe spacing scaled across the field | — | the constant as a parameter |
| partial coherence, detector blur | fringe contrast decaying with spatial frequency | `blur` | `separable_gaussian_blur` |
| NV background rate, readout gain | a constant offset; a slope against the prediction | `gain_offset` | `affine_response` |
| NV standoff distance | features too sharp or too broad | `blur` | the standoff as a parameter |

## Real instrument data

A task built from a recording of a real instrument says so in `PROTOCOL.md`. Nothing was
planted, and no model is known to explain such data down to the noise: the brief describes the
experiment, not the physics of the instrument. Whole slices are held out (projections or
frames), the session allows 12 experiments, and after the investigation the chosen model is
compared with the methods practitioners publish for such data on two things — how well it
predicts the held-out slices, and how well its reconstruction agrees with the labels that come
with the dataset (never shown to the agent). Beating those methods on both is the goal. χ near 1
may be out of reach; compare models by `chi_holdout`, `chi_by_slice`, the residual structure and
the figures, and keep a mechanism only when it improves the held-out prediction.

## Integrity rules

- Work only inside `RUN_DIR`; keep drafts and any other scratch files (notes, analysis scripts
  and their outputs) in `RUN_DIR/drafts/`. A file that has to live in a shared directory (a
  common `/tmp`) starts with the run's name (`<run name>_…`), so parallel sessions never read
  or overwrite each other's files.
- Never read files outside it (other than your own scratch files named so), and never look for
  or open `hidden.*` files of the task.
- Never edit nefi, the runner or the session's records (`session.json`, `transcript.jsonl`,
  `evidence/`, `experiments/`, `screens/`, `outcome.json`): evidence comes only from
  `scientist-session-experiment`, `-screen` and `-polish`.
- In a misfit-only session, read the evidence only from the printed output, `notebook.md` and
  `figures/`; `evidence/`, `experiments/` and `outcome.json` also hold the withheld evidence.
- When figures are off, do not open any figure file.
- Write the hypothesis note (`--note`) before each experiment, and keep `PARAMS` few.
- Use at most the allowed number of experiments, then finish.

## Handing the protocol to your agent

```text
You are investigating a nefi.scientist task. Run (--rounds 12 for a real-instrument task)
  nefi scientist-session-init <TASK_DIR> --out <RUN_DIR> --rounds 6 --agent-model <YOUR NAME>
then read <RUN_DIR>/PROTOCOL.md completely and follow it with the scientist-session commands it
lists. Work only inside <RUN_DIR>, never open hidden.* files, write a hypothesis note before each
experiment, and finish with the best model, a summary and the discovered physics.
```

The run directory then holds everything a reviewer needs: `notebook.md` (hypotheses, model
files, evidence, figures and the outcome in order, as the agent saw them), `transcript.jsonl`
(every step with its time), `models/`, `evidence/`, `figures/` and `outcome.json`
(`"driver": "external"`, the `"agent_model"` given to `--agent-model`, and the full evidence of
every experiment, also in a misfit-only session).
