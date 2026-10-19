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
drives the same five steps through `nefi scientist-session-*` commands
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
list with line numbers.

| constant | meaning |
|---|---|
| `PARAMS` | nuisance parameters estimated jointly with the field: `{"init", "min", "max", "log"}`, at most 12. Each is optimized through a sigmoid on its box (log space with `log: True`), so it never leaves the bracket; estimates are reported in natural units. |
| `PRIOR` | what is known about the unknown, e.g. `"nonnegative + piecewise_constant"` |
| `NOISE` | `"auto"` or `"gaussian"` (least squares, σ known or estimated, stopping at the noise floor RMSE ≤ σ), `"poisson"` (Poisson likelihood for counts, stopping once the mean Poisson deviance per fitted entry reaches 1), `"robust"` (Huber, no stop) or a known σ; the noise-floor stops wait until the annealing of the field has finished |
| `REPRESENTATION` | `"neural"`, `"hash"`, `"grid"` or `"lowrank"` |
| `BUDGET` | optional: `"quick"`, `"default"`, `"thorough"` or steps; it can only lower the task budget (omitted: the task budget) |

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
| `chi_fit`, `chi_holdout` | RMSE / σ on the fitted and on the held-out entries. σ is known or estimated from all observed entries; with `NOISE = "poisson"` each entry uses σ = √prediction. |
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
offset; a residual magnitude growing with the signal, Poisson noise.

## The loop

`Scientist(task, backend, config).run()` drives five tools — `inspect_data`, `propose_model`,
`run_experiment`, `compare_models`, `finish` — and stops when the agent finishes, when the
experiments are spent or the best model is accepted and the last revision improved its score by
no more than 2 % (the agent then gets one turn to finish), after more than three invalid
proposals in a row, or when a token, wall-clock or turn budget runs out. The conversation is
append-only — the system prompt and the tool definitions never change, assistant turns are kept
verbatim — so prompt caching works across the whole investigation. The best model is kept
whatever the agent finally chooses.

| `ScientistConfig` | default | meaning |
|---|---|---|
| `model` | `"claude-opus-5-5"` | language model |
| `max_rounds` | 6 | experiments (1 = one shot) |
| `images` | `True` | send the figures to the model |
| `evidence` | `"full"` | `"misfit_only"` hides the hold-out, residual structure, score and acceptance from the agent everywhere it can look (all still stored for the benchmark); the best model is then the one whose χ_fit is closest to 1 |
| `experiment_timeout` | 900 | wall-clock limit of one experiment (s) |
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
nefi scientist-session-compare runs/agent1
nefi scientist-session-finish runs/agent1 v1 --summary "…" --physics "…"
```

`session-init` copies only the public task files and writes `PROTOCOL.md` (the same protocol and
cheat sheet the language model receives, plus the commands and the session's settings: the
experiment time limit `--timeout`, the evidence mode `--evidence` and whether figures are on,
`--no-images`). Every command prints JSON, is idempotent and can run over ssh; with
`--evidence misfit_only` nothing it prints reveals the withheld evidence. The full protocol,
ready to hand to your own agent, is in [External-agent protocol](scientist/agent_protocol.md).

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
(`nefi.scientist.bench.tasks.REAL_TASK_NAMES`; name them with `--tasks`). The report gives them
their own table, where the `oracle` condition is the task's expert reference model.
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
heat solver and the conversion helpers (`PhysicalScales`).

| known (in the brief) | not stated (the instrument's own physics) |
|---|---|
| plate size and thickness, frame rate, pixel scale (100 mm span 186 camera pixels), frame times, the handbook diffusivity of PVC, that values are raw counts, the solver call | the count offset (about 7800 counts, with a ±25-count camera pattern), the gain from temperature to counts, heat lost through the faces, the in-plane boundary of a cropped window, the ±8 % uneven flash and its timing, the camera blur |

The expert model is NeFTY App. H through `pvc_overrides` (a convective Robin back face,
zero-flux in-plane boundaries of the cropped window) with the instrument's smooth fields: raw
counts = an offset surface + gain × a flash profile × the solver's front-face temperature, both
surfaces quadratic in the in-plane coordinates and started at the cold image and the first
frame of the recording. Over seeds 0–2 it reaches a 2-D IoU of 0.38 ± 0.07 (Dice 0.55, 8 or 9
of the ten holes found, χ_holdout 3.3–3.7), the literal model 0 (χ_holdout ≈ 2700); without the
two surfaces (App. H as published) the expert finds 3 holes. One experiment takes about twice
as long as the simulated thermal task (3.5 minutes on a shared GPU). The score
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
least-squares gain (PSNR, SSIM, RMSE). The expert models (walnut: Beer–Lambert with the
open-beam level of every projection read off its outer bins, a flat-field gradient, a dark
level, quadratic beam hardening, a detector shift and a detector blur; lotus: line integrals
with an air offset, quadratic beam hardening and a detector shift; both with a weak TV prior)
reach 24.9 ± 0.3 dB and 31.5 ± 0.8 dB, against 6.5 and 27.9 dB for the literal models (seeds
0–2, about 1–2 minutes per inversion on one GPU). The rubric records a transmission law, an
open-beam level, an offset, a centre-of-rotation parameter, beam hardening and a blur. The
noise level the runner estimates from these sinograms is several times the scatter of the
open-beam bins, so a χ near 1 is not the noise floor here.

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
