---
description: nefi.scientist — a language model writes the forward model of an instrument as code, nefi inverts it, and an evidence packet decides what to revise.
---

# Discover the forward model

nefi inverts any differentiable forward model from a single measurement. `nefi.scientist`
closes the remaining gap: you bring raw data and a short, possibly incomplete description of
the instrument, and an agent writes the forward model. It proposes the physics as a small
PyTorch file, nefi inverts the data with it while part of the measurement is held out, an
**evidence packet** — fit against the noise floor, held-out prediction, residual structure,
parameter estimates, figures — shows where the physics is missing, and the agent revises the
file. The accepted forward model is what was learned about the instrument; the reconstruction
with it is the one-shot inversion.

```text
brief + data ─► inspect ─► hypothesis (model file) ─► experiment (nefi, hold-out) ─► evidence
                                 ▲                                                     │
                                 └──────────── revise ◄──── analyze ◄──────────────────┘
                                                              └──► finish: model + physics
```

The agent is either a language model behind a small backend interface (the Anthropic API, a
scripted mock, or a replay of a recorded run) or any coding agent you run yourself, which
drives the same steps through `nefi scientist-session-*` commands
([external agents](scientist/agent_protocol.md)). Both leave the same run directory, so the
benchmark scores them the same way.

## Quickstart

```bash
pip install "nefi[scientist]"            # adds the anthropic package; the rest needs nothing extra
python examples/scientist_demo.py --mock # scripted agent, no API key, ~20 s on a laptop CPU
```

The demo builds a camera task whose brief says "pixel values are proportional to the emission"
while the data were simulated on a finer grid with a Gaussian point-spread function and a dark
offset. The scripted agent tests the literal model, sees an edge-localized, correlated residual
and a held-out misfit, adds a blur with a gain and an offset, and finishes with the accepted
model:

```text
camera_demo: 2 experiments, stop: finished
model   chi_fit  chi_hold  struct   score  acc  PSNR vs truth
v1         0.73      1.32    0.08   0.321   no   18.5 dB
v2         0.97      1.16    0.03   0.222  yes   25.5 dB
best model v2: sigma_psf = 1.67 (true 1.8), gain = 1.07, offset = 0.0281 (true 0.05)
```

With a language model (`ANTHROPIC_API_KEY` set):

```python
from nefi.scientist import Scientist, ScientistConfig, Task
from nefi.scientist.llm import AnthropicBackend

task = Task.load("tasks/camera_blur", hidden=False)
outcome = Scientist(task, AnthropicBackend("claude-opus-5-5"), ScientistConfig(max_rounds=6)).run()
print(outcome.best_model_id, outcome.accepted, outcome.finish["discovered_physics"])
print(outcome.notebook_path)                    # the lab notebook of the investigation
```

or from the command line:

```bash
nefi scientist-run tasks/camera_blur                   # Claude Opus 5.5, 6 experiments
nefi scientist-run tasks/camera_blur --mock --rounds 2 # scripted agent
nefi scientist-run tasks/camera_blur --evidence misfit_only --no-images --budget quick
```

## Tasks

A task is a measurement, a brief and the grid of the unknown:

```python
import torch
from nefi.scientist import HoldoutSpec, Task, TaskData

task = Task(
    name="my_camera",
    brief="Widefield microscope; pixel values are proportional to the emission density.",
    shape=(128, 128),                                   # grid of the unknown
    data=TaskData(y, mask=None, noise_std=None, known={"pixel_size_um": 0.65}),
    holdout=HoldoutSpec(kind="random", fraction=0.1),   # or kind="slices", axis=0, every=5
    budget="default",                                   # nefi budget of each experiment
)
task.save("tasks/my_camera")                            # task.yaml + data.npz
```

`noise_std=None` means the noise level is estimated from the data with image-domain stencils
(reliable for locally smooth measurements: images, movies, spectra, time traces); give
`noise_std` for data without local smoothness such as k-space samples. `known` holds the
constants the brief refers to (the agent writes them into its model files). The hold-out is a
deterministic subset of the observed entries that no fit ever sees. Benchmark tasks also carry
a `HiddenTruth` (ground truth, the hidden mechanism, true nuisance values, a rubric, the oracle
model file); it is written to `hidden.yaml` / `hidden.npz`, never shown to the agent, never read
by the runner and never copied into a run directory, so a task directory without those two files
is safe to share.

## The model file

The agent writes one Python module per hypothesis:

```python
"""The camera blurs the emission with a Gaussian point-spread function of
unknown width and adds a constant offset; otherwise pixel values are proportional to the
emission."""
import torch

PARAMS = {
    "sigma_psf": {"init": 1.5, "min": 0.3, "max": 6.0, "log": True},
    "offset": {"init": 0.0, "min": -1.0, "max": 1.0},
}
PRIOR = "nonnegative + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "neural"


def gaussian_blur(x, sigma):
    """Separable Gaussian blur of a 2-D image with zero padding."""
    radius = 18  # three widths at the largest allowed sigma
    r = torch.arange(-radius, radius + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (r / sigma) ** 2)
    k = k / k.sum()
    y = torch.nn.functional.conv2d(x[None, None], k.view(1, 1, -1, 1), padding=(radius, 0))
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1), padding=(0, radius))
    return y[0, 0]


def forward(x, p):
    return gaussian_blur(x, p["sigma_psf"]) + p["offset"]
```

`validate(source)` checks the file **without executing it**: imports only from `torch`,
`math`, `numpy`, `nefi` and `typing`; no file, network or system access and no dynamic code
(`open`, `exec`, `eval`, `compile`, `getattr`, `__import__`, `torch.load`, `numpy.save`, …);
no private or dunder attributes and no assignments into imported modules; `PARAMS`, `PRIOR`,
`NOISE`, `REPRESENTATION` and `BUDGET` are literal constants (defaults `{}`, `"nonnegative"`,
`"auto"`, `"neural"` and the task budget); every parameter has finite bounds; the prior parses in
nefi's [prior DSL](byop.md#the-prior-dsl); `forward(x, p)` is defined. Problems come back as a
list with line numbers. A session then runs the forward of a new file once before it registers
it — the dry run, in the sandbox on the CPU (at most 120 s, no experiment used), with `PARAMS`
at their initial values and the field constant at the start value of its `PRIOR` (1 for
`nonnegative`, the midpoint of `bounded`, 0 for `unconstrained`) — and rejects a file whose
module-level code or forward raises (with the traceback), whose output does not have the data's
shape, holds NaN or infinite values, or does not depend differentiably on `x`: everything that
would end an experiment at its setup. `--no-dry-run` (or `SessionConfig(dry_run=False)`) skips
it.

| constant | meaning |
|---|---|
| `PARAMS` | nuisance parameters estimated jointly with the field: `{"init", "min", "max", "log"}`, at most 12. Each is optimized through a sigmoid on its box (log space with `log: True`), so it never leaves the bracket; estimates are reported in natural units. |
| `PRIOR` | what is known about the unknown, e.g. `"nonnegative + piecewise_constant"` |
| `NOISE` | `"auto"` or `"gaussian"` (least squares, σ known or estimated, stopping at the noise floor RMSE ≤ σ; `"auto"` takes the noise model a task states), `"poisson"` (Poisson likelihood for counts, stopping once the mean Poisson deviance per fitted entry reaches 1), `"robust"` (Huber, no stop), a known σ, or signal-dependent noise as a dict of fixed numbers: `{"kind": "affine", "a": a, "b": b}` (σ = a + b·\|prediction\|) or `{"kind": "poisson_gaussian", "gain": g, "read": r}` (σ² = g·max(prediction, 0) + r²) — weighted least squares with σ per entry from the data, stopping at a mean (residual / σ)² of 1, and χ with σ of the prediction (a dict also changes the balance between the data term and the prior, not only the weighting); the noise-floor stops wait until the annealing of the field has finished |
| `REPRESENTATION` | `"neural"`, `"hash"`, `"grid"` or `"lowrank"` |
| `BUDGET` | optional: `"quick"`, `"default"`, `"thorough"` or steps; it can only lower the task budget (omitted: the task budget) |
| `WARM_START` | optional: `"v3"` starts the inversion from the stored solution of model v3 — every `PARAMS` entry of the same name at v3's estimate, and the field at v3's reconstruction when `REPRESENTATION` and `PRIOR` reproduce it — and continues without re-annealing, so a revision that adds a mechanism is compared on the same footing. A source that stopped at the noise floor keeps its field when the revision meets the floor at once, so such a revision starts from an earlier model or cold |

Model files may also import the tested building blocks of `nefi.scientist.mechanisms`:
`affine_response`, `bounded_polynomial`, `per_slice_drift`, `separable_gaussian_blur`,
`scatter_kernel`, `support_mask`, `saturation`, `beer_lambert` and the σ of the signal-dependent
noise models (`from nefi.scientist.mechanisms import separable_gaussian_blur`); they are
differentiable in their parameters, so a model composes its physics from them.

Module-level code runs once when the file is loaded, so operators, kernels and constant tensors
are built there (a nefi operator named in a brief is called exactly as the brief shows), and
`try`/`except` is allowed. The constants a brief states may be wrong: a suspect one is bracketed
as a parameter around its stated value.

Each experiment wraps `forward` and its parameters in
`FunctionOperator(module, trainable=True)` and calls `nefi.from_forward` with
`Measurement(y, mask = observed & ~holdout, noise_std = σ)` — the ordinary
[bring-your-own-problem](byop.md) path, nothing special. An experiment has a wall-clock limit
(900 s by default); one that fails or is stopped at the limit still counts.

## Reading the evidence

| field | meaning |
|---|---|
| `chi_fit`, `chi_holdout` | RMSE / σ on the fitted and on the held-out entries. σ is known or estimated from all observed entries; with `NOISE = "poisson"` each entry uses σ = √prediction, with a signal-dependent `NOISE` dict its σ at the prediction. A single global σ overestimates χ when the noise grows with the signal. |
| `sigma_data` | the noise level of the data themselves (known or estimated), the same for every model. The estimate can be inflated on structured data (projections, fringes, sharp edges), which ends every fit early at the noise-floor stop: read `noise.by_level` at its lowest level, or the scatter of a region where nothing is measured, and give that σ as `NOISE` |
| `chi_by_slice` | with a hold-out of whole slices (projections, frames): χ of every held-out slice and of the fitted ones, so `chi_holdout` reads as the prediction of slices the fit never saw |
| `residual.mean`, `std`, `skew`, `kurtosis`, `frac_beyond_3sigma` | moments of the residual `data − prediction` in units of σ (fitted entries) |
| `residual.lag1_autocorr` | normalized lag-1 autocorrelation along each axis (≈ 0 when white) |
| `residual.low_freq_fraction`, `low_freq_white`, `low_freq_excess` | residual energy below a quarter of the Nyquist frequency, its white-noise value, and the excess in [0, 1] |
| `residual.corr_with_prediction`, `variance_trend` | correlation of the residual (gain, nonlinearity) and of its magnitude (signal-dependent noise) with the prediction |
| `residual.edge_ratio`, `by_prediction` | residual energy on the strongest edges of the prediction over the rest; mean and rms residual per prediction quintile |
| `residual.structure_score` | `1 − (1 − a)(1 − b)` in [0, 1], `a` = largest \|lag-1\| minus its white-noise band `2/√n_pairs`, `b` = low-frequency excess; 0 = white |
| `params`, `params_at_bound`, `param_sensitivity` | estimates in natural units; the ones within 5 % of a bracket edge, measured in the parameter's own coordinate (log space for `log: True`); and the relative change of the misfit for a relative ±10 % change of each value with the field fixed, which is not meaningful for parameters near zero |
| `score`, `accepted`, `verdict` | `abs(ln χ_holdout) + 0.5·structure + 0.02·n_params` (lower is better); accepted when `0.8 ≤ χ_holdout ≤ 1.25` and `structure < 0.15`; a one-line summary using the noise-floor bands of [`quick_report`](byop.md#reading-quick_report) |

The best model is the accepted model with the lowest score, or the lowest score while none is
accepted; status lines, `compare` and `finish` name it together with the rule that chose it.

Figures: `panel.png` (data | prediction | residual in σ | reconstruction; data with more than two
axes get one row for each of their first, middle and last slice along the leading axis),
`residual_spectrum.png` (radial power, flat at 1 for white noise) and `fit_curve.png` (data loss
per step — for Poisson counts the mean deviance per fitted entry, whose noise floor is 1 — and
data against prediction for fitted and held-out entries). `inspect_data` adds the mean, std,
min and max of every slice of multi-frame data.

Residual signatures the agent is taught to use: a smooth, low-frequency residual means a
missing smooth effect (background, illumination); a residual correlated with the prediction, a
gain or a nonlinearity; a residual concentrated at edges, blur or geometry; a constant bias, an
offset; a residual magnitude growing with the signal, Poisson or other signal-dependent noise. A
screen that fits a negative blur ("sharpening (negative blur) by …": the data are sharper than
the prediction) together with a cartoon-like reconstruction points to a TV prior that is too
strong — the default 0.01 can be far too strong for recorded data, so the agent scans the
strength early — or, along a CT detector, to a projector footprint or binning sharper in the
data than in the model.

## The loop

`Scientist(task, backend, config).run()` drives seven tools — `inspect_data`, `propose_model`,
`run_experiment` (one model, or up to three in one call), `screen_residual`, `polish_model`,
`compare_models`, `finish` — and stops when the agent finishes, when the experiments are spent or
the best model is accepted and the last revision improved its score by no more than 2 % (the
agent then gets one turn to finish, and may polish the chosen model in it), after more than
three invalid proposals in a row, or when a token, wall-clock or turn budget runs out.

Three of the tools make the search broader and its end firmer. `screen_residual` fits candidate
corrections — gains and offsets per slice, response polynomials, blurs, a scatter halo, drifts
and surfaces, shifts, lag, support, a Beer–Lambert map — to the stored residual of a model with
the field held fixed and ranks them by the share of the held-out misfit each would remove; it
costs no experiment, so the agent ranks mechanisms before spending one (a screen is evidence,
not a model). `run_experiment(model_ids=[…])` runs up to three candidate models concurrently
when the GPU has room, one experiment each. `polish_model` reruns the chosen model with a longer
budget from several seeds; its best run becomes the model's evidence and the spread of the
estimates their uncertainty (a run that stops early returns to the best state it measured, and
each run's stop reason is reported next to its steps). The system prompt carries a mechanism
atlas: the standard non-idealities of CT scanners, cameras, thermography, holography and NV
sensing with their residual signatures and the screening candidates that test them. The
conversation is append-only — the system prompt and the tool definitions never change,
assistant turns are kept verbatim — so prompt caching works across the whole investigation. The
best model is kept whatever the agent finally chooses.

| `ScientistConfig` | default | meaning |
|---|---|---|
| `model` | `"claude-opus-5-5"` | language model |
| `max_rounds` | 6 | experiments (1 = one shot) |
| `images` | `True` | send the figures to the model |
| `evidence` | `"full"` | `"misfit_only"` hides the hold-out, residual structure, score and acceptance from the agent everywhere it can look (all still stored for the benchmark); the best model is then the one whose χ_fit is closest to 1 |
| `experiment_timeout` | 900 | wall-clock limit of one experiment (s) |
| `dry_run` | `True` | evaluate the forward of every new model file once in the sandbox before it is registered |
| `effort` | `"high"` | effort level of the model |
| `budget` | task budget | nefi budget of each experiment |
| `max_tokens`, `max_wall_clock`, `max_turns` | unlimited / unlimited / `4·max_rounds + 12` | run budgets |
| `seed`, `device`, `holdout` | 0, `"auto"`, `True` | inversion settings |
| `out`, `run_dir` | `runs/scientist` | run directories `out/<task>/<timestamp>/`, or an exact one |

## The run directory

```text
runs/scientist/<task>/<timestamp>/
  notebook.md        lab notebook: brief, data, each hypothesis and model file, evidence, figures, decisions, outcome
  transcript.jsonl   every event: model turns (with token usage), tool calls and results, experiments
  outcome.json       best model and source, its evidence, all packets, the final summary, usage, time
  session.json  PROTOCOL.md  task/  models/  evidence/  figures/  experiments/
```

The notebook, the transcript, `session.json` and `figures/` show the evidence as the agent saw
it: with `evidence="misfit_only"` they hold only the fit on the fitted entries and the
`panel_misfit` figures, while the full-evidence figures go to `evidence/figures_full/` and the
full packets stay in `evidence/` and `outcome.json`. `Outcome.load(run_dir)` reads the result
back (`outcome.best_recon` is the reconstruction of the best model; `agent_seconds` runs from
the agent's first command to the end, `active_seconds` sums the experiments' wall-clock time,
`compute_seconds` the inversions, and `seconds` counts from the start of the session).
`ReplayBackend("…/transcript.jsonl")` replays the recorded model turns, so a run can be
reproduced without calling the model; experiments are deterministic for a seed.

## External agents

A coding agent that is not called through an API — or a person — can run the same
investigation step by step:

```bash
nefi scientist-session-init tasks/camera_blur --out runs/agent1 --rounds 6
nefi scientist-session-inspect runs/agent1
nefi scientist-session-propose runs/agent1 runs/agent1/drafts/blur.py --note "Gaussian PSF"
nefi scientist-session-experiment runs/agent1 v1
nefi scientist-session-screen runs/agent1 v1                  # rank mechanisms; no experiment
nefi scientist-session-experiment runs/agent1 v2 v3 --parallel   # two candidates at once
nefi scientist-session-polish runs/agent1 v2                  # longer budget, three seeds
nefi scientist-session-compare runs/agent1
nefi scientist-session-finish runs/agent1 v2 --summary "…" --physics "…"
```

`session-init` copies only the public task files and writes `PROTOCOL.md` (the same protocol and
cheat sheet the language model receives, plus the commands and the session's settings: the
experiment time limit `--timeout`, the evidence mode `--evidence` and whether figures are on,
`--no-images`). Every command prints JSON, is idempotent and can run over ssh; with
`--evidence misfit_only` nothing it prints reveals the withheld evidence. `session-propose`
dry-runs the forward of a new file (`--no-dry-run` skips it, here or for the whole session at
`session-init`). A polish can take more than ten minutes, so an agent whose shell tool has a
foreground time limit runs it in the background, and scratch files that must live in a shared
directory carry the run's name as a prefix. The full protocol, ready to hand to your own agent,
is in [External-agent protocol](scientist/agent_protocol.md).

## Language-model backends

| backend | what it does |
|---|---|
| `AnthropicBackend(model, effort="high")` | Messages API with tool use and image blocks (figures downscaled to ≤ 768 px), a cache breakpoint on the static system prompt plus automatic caching of the conversation, adaptive thinking with summarized reasoning in the notebook, optional server-side refusal fallbacks, retries with backoff on rate limits, overload and server errors, and token usage with a cost estimate. The key is read from `ANTHROPIC_API_KEY` only and never written anywhere. |
| `MockBackend(script=None)` | replays scripted tool calls; the built-in script tests the literal model of a camera and then a blur with gain and offset. Scripts are JSON/YAML lists of `{"tool", "input", "text"}` steps (`--script FILE`). |
| `ReplayBackend(transcript)` | replays the model turns recorded in a run (`--replay FILE`). |

Any object with `name` and `complete(system=, messages=, tools=, max_tokens=) -> Completion`
works as a backend.

## Benchmark

`nefi.scientist.bench` generates hidden-physics tasks — each brief omits one mechanism that the
data generator includes (a blur, a saturation, Poisson counts, a background, a wrong distance,
…) and the data come from a finer grid or an independent simulator — and scores investigations
automatically: reconstruction quality against the hidden truth and against the literal and
oracle models, the fit of the accepted model, whether the hidden mechanism was recovered, and
the cost in rounds, tokens, agent time (first command to finish) and experiment time. Briefs
that hand the agent a nefi operator state its exact call and the shape it returns. `nefi
scientist-make-task`, `nefi scientist-bench` and `nefi scientist-report` drive it; the
[design document](scientist/design.md#9-hidden-physics-benchmark) lists the tasks and
conditions.

## Real instrument data

Benchmark tasks can also be recordings of a real instrument. Their data are what the camera or
detector wrote, prepared only the way every user prepares them (a window, pixel binning, a
subset of frames); their briefs describe the experiment as its owner would; and nothing is
planted: whatever the instrument does beyond the brief (offsets and gains, losses, uneven
illumination, blur) is there to be found. A real task is scored by the labels its dataset
provides, since there is no pixel truth, and its rubric only records which mechanisms a model
contains (`mechanisms_present`), never a verdict.

Datasets are never downloaded by nefi. Put them under one directory and point `NEFI_DATA` at
it:

```bash
export NEFI_DATA=/data/nefi            # e.g. $NEFI_DATA/pvc/irtpvc/Z_005.mat
nefi scientist-make-task real_pvc_thermography --out tasks/pvc_plate
nefi scientist-bench --tasks real_pvc_thermography --conditions literal,oracle --seeds 3 \
    --out runs/bench_real
```

Real tasks are registered like the simulated ones but are not in the default grid
(`nefi.scientist.bench.tasks.REAL_TASK_NAMES`; name them with `--tasks`). Their hold-out is whole
slices — every 6th projection of a CT scan, three of the twelve frames of the thermography movie
— so `chi_holdout` measures how well a model predicts data it never saw, and the benchmark's
`predictive_chi` scores that prediction for every condition with the same data-derived σ (a
model's own noise declaration cannot move it). Agent conditions get 12 experiments on a real
task (`real_scientist` is the scientist with 12 everywhere), and the task prompt states the goal:
beat the methods practitioners publish for such data on the predictive hold-out and on the
dataset's labels.

Those methods are fixed conditions of the benchmark (`nefi.scientist.bench.human`), run as
published on the fitted entries only and scored like the agents' models: for CT `fbp`
(filtered back-projection of the log-transformed data, nominal geometry), `tikhonov` (the
datasets' own Tikhonov script: α = 10, conjugate gradients with MATLAB `pcg` defaults) and
`tv_nominal` (non-negative TV-regularized least squares, nominal geometry, the weight by
cross-validation inside the fitted projections); for thermography `nefty_app_h` (the NeFTY
App. H model as published), `ppt` (pulsed phase thermography) and `tsr` (thermographic signal
reconstruction). The report gives real tasks their own tables — every condition, with the
`oracle` condition shown as `reference` (the task's hand-built reference model), and a
`human_baselines` table with the definition and citation of each method:

```bash
nefi scientist-bench --tasks real_walnut_ct,real_lotus_ct,real_pvc_thermography \
    --conditions literal,fbp,tikhonov,tv_nominal,nefty_app_h,ppt,tsr,oracle --seeds 3 \
    --out runs/bench_real
```

`tasks.data_root(...)` resolves paths under `NEFI_DATA` and `tasks.data_available(...)` checks
for them.

### Flash thermography of a PVC plate

`real_pvc_thermography` (public name `flash_thermography_plate`) uses the PVC-Infrared dataset
(Wei, Osman, Valeske and Maldague, *Applied Sciences* 13(5):2901, 2023, CC BY 4.0; Kaggle
`ziangwei/irtpvc`): 19 pulsed-thermography recordings of 100 × 100 × 5 mm PVC plates with
flat-bottom holes, 256 × 320 pixels, 1810 frames at 10 Hz in raw camera counts, each with a 2-D
defect mask. nefi expects `$NEFI_DATA/pvc/irtpvc/Z_005.mat` (variables `imageArray`, `Fs`) and
`Z_005_mask.png`.

The task takes sequence Z_005 (ten holes, 2 to 15 mm across, whose surface contrast peaks
between 3 and 21 s after the flash), an 86 × 86 mm window of the plate averaged into 32 × 32 data
pixels, and 12 frames between 0 and 36 s after the first frame after the flash, roughly
log-spaced. The values stay raw counts. The unknown is the diffusivity on a 32 × 32 × 16 grid in
the unitless (Fourier-number) form of the
[thermal-tomography instance](instances/thermal_tomography.md), and the brief hands over the
heat solver and the conversion helpers (`PhysicalScales`): first the plain solver call, then its
[options for recorded data](instances/thermal_tomography.md#solver-options-for-recorded-data)
(graded depth cells, sub-step counts per second, the depth-line solver, a flash of finite length
with a time offset, Robin coefficients of both faces and an in-plane amplitude map as
differentiable call arguments, the front-face read-out) with their call conventions, without
saying which of them the recording needs.

| known (in the brief) | not stated (the instrument's own physics) |
|---|---|
| plate size and thickness, frame rate, pixel scale (100 mm span 186 camera pixels), frame times, the handbook diffusivity of PVC, that values are raw counts, the solver call and its options | the count offset (about 7800 counts, with a ±25-count camera pattern), the gain from temperature to counts, heat lost through the faces, the in-plane boundary of a cropped window, the ±8 % uneven flash and its timing, the camera blur |

The reference model (the `oracle` condition) is NeFTY App. H through `pvc_overrides` (a
convective Robin back face, zero-flux in-plane boundaries of the cropped window) with the
instrument's smooth fields, on the brief's second solver: raw counts = an offset surface + gain ×
the front-face temperature of a flash that starts a fitted delay before the first frame, its
lamp profile entering the initial temperature, with a fitted back-face coefficient, both
surfaces quadratic in the in-plane coordinates and started at the cold image and the first
frame of the recording. Over seeds 0–2 it reaches χ_holdout 1.33–1.45 on the three held-out
frames, a bulk diffusivity at the stated value (the delay it fits, 0.164–0.168 s, matches the
recording's cooling law) and a 2-D IoU of 0.27 (Dice 0.43, 7 or 8 of the ten holes found). The
previous reference, the same surfaces on the plain solver (`hidden.extra["uniform_reference_source"]`),
fits less well (χ_holdout 3.2–4.0, a bulk diffusivity twice the stated value) but scores a
higher footprint (IoU 0.34–0.43, Dice 0.51–0.60, 8 or 9 holes): the very shallow 15-mm hole,
at the resolution of the 0.31-mm depth cells, is where the two differ. The literal model scores 0
(χ_holdout ≈ 2700); without the two surfaces (App. H as published) the previous reference finds
3 holes. Of the published methods (the human baselines), pulsed phase thermography on the nine
fitted frames finds all ten holes (IoU 0.51, Dice 0.68, recall 0.99), more than any fitted
diffusivity; TSR finds 9 at IoU 0.11, and the `nefty_app_h` condition 3 (IoU 0.16, predictive χ
3.0). One experiment takes about twice as long as the simulated thermal task (3.5 to 4
minutes on a shared GPU; ≈ 25 minutes on a GPU fully loaded by other jobs). The score
(`pvc_defects`) projects the recovered diffusivity to a 2-D
defect footprint with the App. H.3 rule and compares it with the dataset's mask on the data
grid: `iou_2d`, `dice_2d`, precision, recall and the number of the ten holes found. The rubric
records an offset, a gain, a back-face loss, zero-flux in-plane boundaries, an uneven flash, a
fitted flash timing or layer depth, and a blur. Another sequence is one call away:
`tasks.pvc_bundle("Z_004", overrides={"crop": (40, 88, 160)})` (crop: first row, first column
and side of the window in camera pixels).

### X-ray micro-CT of a walnut and a lotus root

`real_walnut_ct` (public name `microct_walnut`) and `real_lotus_ct` (`microct_lotus`) use two
open FIPS datasets (CC BY 4.0) recorded with laboratory cone-beam micro-CT scanners: the walnut
of Hämäläinen et al. 2015 ([arXiv:1502.04064](https://arxiv.org/abs/1502.04064)) and the lotus
root of Bubba et al. 2016 ([arXiv:1609.07299](https://arxiv.org/abs/1609.07299)). The central
detector row of each scan is a fan-beam measurement. nefi expects

| file | variable | content |
|---|---|---|
| `$NEFI_DATA/fips/walnut/FullSizeSinograms.mat` | `sinogram120` | raw readings, 2296 detector pixels × 120 projections at 3° (uint16, no flat-field correction, no log) |
| `$NEFI_DATA/fips/walnut/GroundTruthReconstruction.mat` | `FBP1200` | the dataset's filtered back-projection of a 1200-projection scan of the same slice |
| `$NEFI_DATA/fips/lotus/sinogram.mat` | `sinogram` | 2240 pixels × 366 projections at 1°, log-transformed by the scanner software |

The walnut task averages the readings in groups of 14 pixels (data 120 × 164, unknown 164 × 164
pixels of 0.257 mm); the lotus task keeps every third projection and averages groups of 16
pixels (data 120 × 140, unknown 128 × 128 pixels of 0.686 mm). Both briefs hand over
`nefi.physics.fanbeam.FanBeamOperator` built for the nominal geometry: a differentiable
fan-beam projector for a flat detector (every ray sampled each half pixel with bilinear
interpolation, all views in one batched call; adjoint by autograd) with differentiable
calibration values for a detector shift, an angle offset and a detector tilt, and a fan-beam
filtered back-projection. On the walnut dataset's own sparse system matrix it agrees to a
correlation of 0.99996 with the same scale and no shift.

| known (in the brief) | not stated (the instrument's own physics) |
|---|---|
| focus-to-axis and focus-to-detector distances, detector pixels and binning, the angles, the tube voltage, the grid, the projector call; walnut: the file holds the detector readings; lotus: the projection data as exported | walnut: the transmission law and the open-beam level (2176–2224 counts, drifting 2 % over the scan), a dark level, the centre of rotation (the data want a detector shift of about +0.26 mm), beam hardening, the detector blur; lotus: the data are already log-transformed and sit on an air level of about 0.05, the centre of rotation (+0.31 mm), beam hardening |

The walnut's reference is the dataset's FBP1200 averaged onto the task grid, its air level
removed and scaled to 1/mm against the readings. The lotus record has none, so nefi
reconstructs all 360 projections (`tasks.lotus_reference`: TV-regularized least squares on a
twice finer grid at the calibrated detector shift, about 20 s on a GPU). Both are dense-scan
linear reconstructions that keep the scanner's beam hardening: references, not truths.
`ct_support` scores a reconstruction inside the object support after a non-negative
least-squares gain (PSNR, SSIM, RMSE). The hand-built reference models (walnut: Beer–Lambert
with the open-beam level of every projection read off its outer bins, a flat-field gradient, a
dark level, quadratic beam hardening, a detector shift and a detector blur; lotus: line
integrals with an air offset, quadratic beam hardening and a detector shift; both with a weak
TV prior) and the published methods score, with every 6th projection held out (seeds 0–2):

| method | walnut PSNR / SSIM | walnut predictive χ | lotus PSNR / SSIM | lotus predictive χ |
|---|---|---|---|---|
| literal | 6.5 / 0.06 | 8.84 | 27.8 / 0.81 | 5.85 |
| `fbp` | 22.0 / 0.73 | 7.93 | 30.0 / 0.87 | 7.36 |
| `tikhonov` | 19.7 / 0.73 | 5.34 | 30.1 / 0.87 | 5.99 |
| `tv_nominal` | 24.1 / 0.89 | 3.06 | 34.1 / 0.95 | 5.21 |
| reference | 24.8 / 0.91 | 1.17 | 31.3 / 0.93 | 3.32 |

The reference predicts projections it never saw far better than any nominal-geometry method,
while on the dataset labels TV-regularized least squares comes within 0.7 dB of it (walnut)
or beats it (lotus, whose reference reconstruction is itself TV-regularized). The rubric
records a transmission law, an open-beam level, an offset, a centre-of-rotation parameter,
beam hardening and a blur. The noise level the runner estimates from these sinograms is
several times the scatter of the open-beam bins, so a χ near 1 is not the noise floor here.

### Transfer to a second recording

A forward model that describes the instrument also predicts other recordings of that
instrument; a model of one recording's data does not. The transfer test takes the model a run
accepted, freezes its instrument parameters at the values fitted on the task and applies it to
a second recording of the same instrument. Its predictive χ there is the discovery metric:

```bash
nefi scientist-bench --collect --transfer --out runs/bench_real     # every finished run
nefi scientist-transfer runs/bench_real/microct_walnut/scientist/seed0   # one run
```

A model file marks the parameters that legitimately change between recordings with
`"per_scan": True` in `PARAMS`; everything else is the instrument and stays at its fitted value:

```python
PARAMS = {
    "i0": {"init": 2200.0, "min": 1500.0, "max": 3000.0, "per_scan": True},   # tube output
    "drift": {"init": 0.0, "min": -0.2, "max": 0.2, "per_scan": True},        # over the scan
    "dark": {"init": 0.0, "min": -200.0, "max": 600.0},                        # the detector
    "det_shift_mm": {"init": 0.0, "min": -1.5, "max": 1.5},                    # the geometry
}
```

Constants stay as written, so numbers read off the first recording (a table of per-projection
levels, an ambient level) do not follow the second one. `--per-scan a,b` names the per-scan
parameters of a file written without the flags, `--per-scan all` refits everything (the
in-sample bound on the second recording).

| task | second recording | mode |
|---|---|---|
| walnut | the dataset's separate 1200-projection scan of the same slice: 120 views at 1.5 + 3k°, between the task's views, binned like the task; its tube output drifts by 20 % over the scan (2 % in the task's scan) | the field is inverted again with the frozen model; χ of its held-out projections, PSNR / SSIM against its FBP1200 |
| lotus | the 240 projections of the 360-projection scan that the task never uses (1° and 2° after its views) | prediction only: the field fitted on the task, every parameter at its fitted value, the projector aimed at the unused angles |
| PVC plate | sequence Z_014 of the same camera, flash and plate type (18 other holes), the task's window, binning and frames | the field is inverted again with the frozen model; χ of its held-out frames, IoU / Dice against its mask |

The fixed conditions follow their own rules on the second recording: the literal and reference
model files are written for it by the task generator (the walnut reference reads the open-beam
level of every projection off that scan), with the reference's instrument parameters frozen;
the published methods run again (and their lotus reconstruction is projected at the unused
angles). The report adds a "Transfer to a second recording" table with the predictive χ on the
task next to the transfer χ and the second recording's labels; `transfer.json` in each run's
`transfer/` directory holds the frozen and refitted values. The forward of a prediction runs
in the same kind of separate, limited process as an experiment. The fixed conditions (seed 0,
predictive χ on the task → on the second recording; IoU on Z_014 in brackets):

| method | walnut | lotus | PVC plate |
|---|---|---|---|
| literal | 8.65 → 14.2 | 5.76 → 5.62 | 2644 → 2689 (0) |
| `fbp` | 7.93 → 20.3 | 7.36 → 6.67 | |
| `tikhonov` | 5.34 → 12.8 | 5.99 → 5.09 | |
| `tv_nominal` | 3.06 → 12.1 | 5.21 → 4.92 | |
| `nefty_app_h` | | | 2.99 → 2.82 (0.22) |
| `ppt` | | | — (0.62, 16 of 18 holes) |
| reference | 1.17 → 1.21 | 3.39 → 3.27 | 1.37 → 1.55 (0.24) |

The walnut reference keeps its prediction on a scan whose tube output drifts ten times more,
with all five scanner parameters frozen (refitting them there gains 2 %), while the methods
with the nominal physics lose theirs: one open-beam level cannot follow the drift. On the PVC
plate the frozen and the fully refitted reference predict Z_014 alike (1.55 and 1.56).

`python -m nefi.scientist.bench.facts --out DIR` checks instrument properties on the raw
recordings (the walnut scanner's open-beam drift in both scans, the first frames after the flash
in all 19 PVC sequences, a scatter kernel on the lotus's unused projections) and writes
`facts.md`.

## Safety

Model files run only in a separate process started by `nefi.scientist.sandbox.run`: the static
allow-list is checked first, the runner executes the file with a restricted set of builtins and
an import guard, the process gets a minimal environment (no API keys, tokens or cloud
credentials), its own process group, captured output, CPU-time and file-size limits (and an
address-space limit on CPU-only machines when you set `memory_mb`), and a wall-clock timeout
that kills it. These layers are defence in depth for code written by a language model, not a
jail for hostile code: run campaigns under an account without access to secrets. Transcripts,
model files, evidence and figures are kept per run, so every number in a report maps to a run
directory and a seed.
