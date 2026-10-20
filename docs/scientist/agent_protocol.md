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
| start | `nefi scientist-session-init TASK_DIR --out RUN_DIR [--rounds N] [--budget B] [--seed S] [--evidence full\|misfit_only] [--no-images] [--timeout S] [--agent-model NAME]` | 0, 2 |
| inspect | `nefi scientist-session-inspect RUN_DIR` | 0 |
| propose | `nefi scientist-session-propose RUN_DIR MODEL_FILE --note "hypothesis in one paragraph"` | 0, 1 rejected, 2 |
| experiment | `nefi scientist-session-experiment RUN_DIR v{k} [--timeout S]` | 0, 1 model failed, 2 |
| compare | `nefi scientist-session-compare RUN_DIR` | 0 |
| finish | `nefi scientist-session-finish RUN_DIR v{k} --summary "…" --physics "…" [--agent-model NAME]` | 0, 2 |

Every command prints plain JSON on stdout (`compare` adds a markdown table after the JSON),
never prompts, never uses colour, and is safe to repeat: initializing an existing session with
the same settings reports `"status": "exists"`, proposing an identical file returns its existing
id, running a model again returns its stored evidence, and finishing again with the same
arguments returns the same outcome. Exit code 2 means the command was refused (unknown model,
no experiments left, closed session, bad arguments) and the reason is printed on stderr. The
commands can be run over ssh on the machine that holds the run directory; experiments use its
GPU when one is available. Set `NEFI_CLI=argparse` for plain-text help and usage messages.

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
constant can be bracketed as a parameter around its value). Start with the literal model of the
brief. Write the model file in `RUN_DIR/drafts/` (the contract is in `PROTOCOL.md`; one
mechanism per revision; few parameters with physical brackets). Operators, kernels and constant
tensors can be built once at module level — a nefi operator the brief names is called exactly as
the brief shows — and `try`/`except` is allowed.

**3 · Propose.** `scientist-session-propose RUN_DIR drafts/m1.py --note "…"` validates the file
without executing it and registers it as the next `v{k}` (a copy goes to `models/`). On exit
code 1 the printed `errors` list the problems with line numbers; fix the draft and propose again.

**4 · Experiment.** `scientist-session-experiment RUN_DIR v{k}` inverts the data with the model
in a sandbox (held-out entries never enter the fit) and prints the evidence packet with the
paths of its figures. Each call uses one of the `--rounds` experiments, also when the model fails
or the inversion is stopped at the wall-clock limit. The hold-out is stated in `PROTOCOL.md`:
random entries (10 % on the simulated tasks) or whole slices of the data — every 6th projection
of a CT scan, three of the twelve frames of a thermography movie on the real tasks — and then
`chi_holdout` measures how well the model predicts projections or frames the fit never saw.

**5 · Analyze and decide.** Read the packet and the figures:

- **accepted** — `0.8 ≤ chi_holdout ≤ 1.25` and `residual.structure_score < 0.15`;
- **score** — `|ln chi_holdout| + 0.5 · structure_score + 0.02 · n_params`, lower is better;
- **best model** — the accepted model with the lowest score, or the lowest score while none is
  accepted; the `status` line names it and the rule that chose it;
- **stop** when the best model is accepted and the last revision improved the best score by no
  more than 2 % (a worse score counts as no improvement), or when the experiments are spent;
  otherwise revise (back to step 2) with the residual signatures below. Once the physics is
  accepted, do not spend experiments on prior-strength tweaks.

**6 · Finish.** `scientist-session-finish RUN_DIR v{k} --summary "…" --physics "…"` closes the
session and writes `outcome.json`. `--summary`: what was tested and what the evidence showed;
`--physics`: the mechanisms of the chosen model with parameter values and units ("Gaussian PSF,
σ = 1.8 px; offset 0.05"). Choose the best model unless a simpler one is as good.

## Output fields

`scientist-session-inspect`:

| field | meaning |
|---|---|
| `unknown`, `data`, `known`, `holdout`, `budget`, `experiments` | the task: grid of the unknown, measurement shape and observed fraction, constants of the brief, hold-out, nefi budget per experiment, experiments allowed and used |
| `values` | range, mean, std, percentiles, fractions negative / zero, `integer_valued` (counts) |
| `noise` | `known_sigma` or `estimated_sigma` (with the `estimator`), `snr`, `by_level` (σ in bins of the local signal level; a rising σ points to Poisson noise) |
| `structure` | lag-1 autocorrelation per axis and low-frequency fraction of the data |
| `frames` | data with more than two axes only: `mean`, `std`, `min`, `max` of every slice along the leading axis (`axis`, `n`) |
| `figures` | paths of the thumbnails |

`scientist-session-propose`: on success `model_id`, `hypothesis` (the docstring), `params`,
`prior`, `noise`, `representation`, `budget`, `n_params`, `warnings`, `file`; on rejection
`errors`.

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
| `field`, `run` | reconstruction statistics; steps, stop reasons (`discrepancy`: the noise floor, RMSE ≤ σ, a mean Poisson deviance ≤ 1 or a mean (residual / σ)² ≤ 1 per fitted entry), time, device, data-loss curve, nefi's decisions |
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

`scientist-session-compare`: `models` (rows best first), `best`, `best_rule`, `best_params`,
`ranking`, `experiments_used`, `experiments_left`. `scientist-session-finish`: the outcome
summary — chosen and best model with the rule that chose it, parameters (and, with full
evidence, acceptance, score, χ_holdout and structure), experiments, `agent_seconds` (first
command to finish), `active_seconds` (wall-clock time of the experiments), `seconds` (since
`session-init`), the path of `outcome.json` and of the notebook.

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

- Work only inside `RUN_DIR`; keep drafts in `RUN_DIR/drafts/`.
- Never read files outside it, and never look for or open `hidden.*` files of the task.
- Never edit nefi, the runner or the session's records (`session.json`, `transcript.jsonl`,
  `evidence/`, `experiments/`, `outcome.json`): evidence comes only from
  `scientist-session-experiment`.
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
