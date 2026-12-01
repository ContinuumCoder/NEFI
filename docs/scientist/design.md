# nefi.scientist: design

One-shot inverse problems with an agent that writes the physics. `nefi` inverts any
differentiable forward model from a single measurement; `nefi.scientist` closes the remaining
loop: given raw data and a short, possibly incomplete description of the instrument, a language
model proposes the forward model as PyTorch code, nefi inverts it, an *evidence packet* (data fit
against the noise floor, held-out prediction, residual structure, parameter estimates, figures)
tells the model where the physics is missing, and the model revises the code. The accepted forward
model is a piece of discovered knowledge about the instrument; the reconstruction is the one-shot
inversion.

This document is the contract the implementation follows. The pipeline is the product; the
language model is an exchangeable tool-using component behind a small backend interface.

## 1. Scope and non-goals

- In scope: the loop, its tools, a sandbox for model code, the evidence packet, a hidden-physics
  benchmark with automatic scoring, baselines, a campaign runner and a CLI.
- Out of scope: training models, long-horizon autonomy, web search, editing nefi itself. The agent
  only writes forward models, priors, noise models and nuisance parameters, and reads evidence.

## 2. Package layout

```
nefi/scientist/
  __init__.py       # Scientist, ScientistConfig, run_task, Session, Task, ... public re-exports
  task.py           # Task, TaskData, HiddenTruth, HoldoutSpec, load/save (YAML + NPZ), copy_public
  model_spec.py     # the contract for agent-written model files (validation, parsing, NuisanceForward,
                    #   restricted loading for the runner)
  sandbox.py        # static check + `python -m nefi.scientist.runner WORKDIR` in a limited process;
                    #   the job contract (job.json, file names); the dry run of a proposal
  runner.py         # the experiment: builds the problem, inverts, writes evidence, recon and figures;
                    #   a dry run evaluates the forward once instead
  evidence.py       # EvidencePacket, ResidualStats, score / acceptance / verdict, data statistics, figures
  screening.py      # residual screening: candidate corrections fitted to a stored residual (§13)
  mechanisms.py     # tested building blocks a model file may import (§13), data_stat (v2.2)
  noise.py          # the noise level function of the data: the shared noise map (v2.2)
  data_context.py   # the recording data_stat reads, registered by the runner and the transfer
  llm.py            # LLMBackend protocol; Completion, Usage; AnthropicBackend; MockBackend; ReplayBackend
  prompts.py        # system prompt (protocol + nefi cheat sheet), task prompt, stage messages, PROTOCOL.md
  session.py        # Session: the persisted run directory both drivers use; SessionConfig; Outcome
  tools.py          # tool schemas and handlers over a Session
  loop.py           # Scientist: the conversation with a language model, budgets, stop rules
  notebook.py       # markdown lab notebook + transcript (JSONL)
  cli.py            # implementations of the `nefi scientist-*` commands (declared in nefi/cli.py)
  bench/
    __init__.py
    tasks.py        # hidden-physics task generators (registry)
    baselines.py    # literal (brief-only) and oracle / reference forward models per task
    human.py        # published methods of the real tasks (FBP, Tikhonov, TV; App. H, PPT, TSR)
    evaluate.py     # metrics against the hidden truth, mechanism rubric, predictive χ
    campaign.py     # tasks × conditions × seeds, sharding, CSV + markdown report
    transfer.py     # the transfer test: an accepted model on a second recording (§13)
    facts.py        # candidate instrument facts of the real tasks, checked on the recordings
    commands.py     # make_task / bench / report / transfer behind the CLI commands
```

Optional dependency: `pip install "nefi[scientist]"` adds `anthropic`. Everything except
`AnthropicBackend` works without it (tests use `MockBackend`).

## 3. Task

```python
@dataclass
class TaskData:
    y: Tensor                     # the measurement (real or complex)
    mask: Tensor | None = None    # 1/0 observed entries (broadcastable to y)
    noise_std: float | None = None  # known noise, else None
    known: dict[str, Any] = {}    # constants the brief may refer to (pixel size, wavelengths, ...)
    noise_model: str | dict | None = None   # the noise model a user of the instrument knows:
                                  # "gaussian" | "poisson" | an affine / poisson_gaussian NOISE
                                  # dict (§4); public: a hint in the task prompt, the model for
                                  # NOISE = "auto", the σ of the predictive χ (§9); None: unknown

@dataclass
class HoldoutSpec:
    kind: str = "random"          # "random" | "slices" | "none"
    fraction: float = 0.1         # random: fraction of the observed entries
    axis: int = 0; every: int = 5; offset: int | None = None   # slices (offset default every // 2)
    seed: int = 0                 # random
    def mask(shape, observed=None) -> BoolTensor   # held-out entries, a subset of observed
    def slice_indices(n) -> list[int]              # held-out slices along an axis of length n
    def describe(shape=None) -> str                # with the data shape: "20 of 120 (indices …)"

@dataclass
class HiddenTruth:               # NEVER shown to the agent
    gt: Tensor | dict[str, Tensor] | None = None   # ground-truth field(s); .field(name="x")
    mechanism: str = ""           # the hidden physics in words
    params: dict[str, float] = {} # true nuisance values (natural units)
    rubric: dict[str, Any] = {}   # benchmark rubric (tolerances, structural checks)
    oracle_source: str | None = None   # the true forward as a model file
    arrays: dict[str, Tensor] = {}     # further hidden arrays
    extra: dict[str, Any] = {}

@dataclass(kw_only=True)          # construct with keywords
class Task:
    name: str
    brief: str                    # natural-language description of the instrument (may be incomplete)
    shape: tuple[int, ...]        # grid of the unknown
    data: TaskData
    extent: tuple[tuple[float, float], ...] | None = None
    field_names: tuple[str, ...] = ("x",)   # the first is the unknown passed to forward(x, p)
    holdout: HoldoutSpec = HoldoutSpec()
    budget: str | int = "default" # nefi budget for each experiment
    hidden: HiddenTruth | None = None
    meta: dict[str, Any] = {}     # public metadata (generator, seed, units, real_data, ...)
    # observed_mask(), holdout_mask(), fit_mask(), public(), summary(), save(dir, include_hidden=True),
    # Task.load(dir, hidden=True), Task.has_hidden(dir), real_data (meta["real_data"])
```

`Task.summary()` (what the agent is told) adds `holdout_kind` and `real_data` to the brief,
shapes, noise, constants, hold-out description and budget, and `data.noise_model` when the task
declares one. A declared noise model is written to `task.yaml` only when there is one, so the
digests of existing tasks do not change.

`Task.public()` returns the agent-visible part only. `Task.save(dir)` writes `task.yaml` +
`data.npz` and, when there is a hidden truth, `hidden.yaml` + `hidden.npz` (ground truth under
`gt` or `gt__<name>`, further arrays under `arr__<key>`); saving without it removes stale hidden
files. `Task.load(dir, hidden=False)` never opens them, and `copy_public(src, dst)` copies only
`task.yaml` and `data.npz`, so a public task directory can be shipped without the truth. The
runner supports one unknown field per task (`field_names[0]`); several unknowns are rejected with a
clear error.

## 4. The model file (what the agent writes)

A single Python module `model_v{k}.py`:

```python
"""One paragraph: the hypothesis, in words."""
import torch, math
import nefi                       # allowed: torch, math, numpy, nefi, typing

PARAMS = {                        # nuisance parameters nefi estimates jointly with the field
    "sigma_psf": {"init": 1.5, "min": 0.3, "max": 6.0, "log": True},
    "offset":    {"init": 0.0, "min": -1.0, "max": 1.0},
}
PRIOR = "nonnegative + piecewise_constant"   # nefi prior DSL (one head prior + penalties)
NOISE = "auto"                    # "auto" | "gaussian" | "poisson" | "robust" | float sigma |
                                  # {"kind": "affine", "a": a, "b": b} |
                                  # {"kind": "poisson_gaussian", "gain": g, "read": r}
REPRESENTATION = "neural"         # "neural" | "hash" | "grid" | "lowrank"
BUDGET = "default"                # may only lower the task budget
WARM_START = "v3"                 # optional: start from the stored solution of v3 (§13)

def forward(x, p):                # x: field tensor of task.shape, p: dict name -> 0-d tensor
    ...
    return y_pred                 # must match task.data.y.shape (real; complex allowed)
```

Besides torch, math, numpy, nefi and typing, a model file may import the building blocks of
`nefi.scientist.mechanisms` (`from nefi.scientist.mechanisms import …`, `import
nefi.scientist.mechanisms as mech` or `from nefi.scientist import mechanisms`;
`model_spec.MECHANISMS_MODULE`); every other part of `nefi.scientist` stays off limits, statically
and in the runtime import guard. `WARM_START` is a model id (`"v3"`, `"3"`, `"model_v3"`
normalize to `"v3"`; `ModelSpec.warm_start`), never the model itself; the session requires it to
name a registered model at proposal and a successful experiment at run time.

A signal-dependent `NOISE` is a dict of fixed numbers (finite, `>= 0`, not all zero; read off the
data, not fitted): `affine` means σ = a + b·|y_pred| per entry, `poisson_gaussian` means
σ² = gain·max(y_pred, 0) + read². `model_spec.parse_noise(value) -> (noise, errors)` normalizes
every `NOISE` form (the same rules check a task's declared `noise_model`), `noise_label(noise)`
prints it.

`model_spec.validate(source, *, model_id=None) -> ModelSpec` parses the module with `ast` and
never executes it. It enforces the allow-list (imports from torch, math, numpy, nefi, typing and
`__future__` only, plus `nefi.scientist.mechanisms`; no relative or star imports; no
`exec/eval/compile/open/__import__/getattr/
setattr/delattr/globals/locals/vars/input`; no attribute named after a system module
(`os/sys/subprocess/socket/importlib/shutil/pathlib/...`) or an I/O, compilation or process entry
point of the allowed libraries (`load`, `save`, `from_file`, `hub`, `compile`, ...); no private or
dunder attributes except `__init__`; no assignments into imported modules), requires the six
constants to be literals assigned once at top level (defaults `{}`, `"nonnegative"`, `"auto"`,
`"neural"`, no warm start; an omitted `BUDGET` means the task budget, a given one can only lower
it), checks
`PARAMS` (≤ 12 entries, identifier names, finite `min < max`,
`min > 0` with `log`, `min <= init <= max`, `init` defaulting to the (geometric) midpoint), parses
`PRIOR` with the prior DSL, checks `forward(x, p)`, and returns
`ModelSpec(source, hypothesis, params: dict[str, ParamSpec], prior, noise, representation,
budget, model_id, warnings, warm_start)`. Every problem is reported at once with its line number
(`ModelValidationError.errors`); `check_source` is the non-raising variant.

`NuisanceForward(forward, params)` is the trainable module: each parameter is a raw scalar `h`
with natural value `min + (max − min)·σ(h)` (in log space when `log: true`), so the optimizer
cannot leave the box; `at_bounds()` names the estimates within `AT_BOUND_TOL = 5 %` of a box
edge, measured in that transformed coordinate. `load_module(source)` executes a validated file
with a restricted set of builtins and an import guard; only the runner calls it. Module-level
code runs once at load, so a model file builds its operators, kernels and constant tensors
there (nefi operators follow the device of their input; module-level tensors are moved inside
`forward`), and `try`/`except` is allowed.

## 5. Experiment runner and sandbox

```python
sandbox.run(model_source, task_dir, workdir, timeout=900.0, *, model_id="model", seed=0,
            device="auto", holdout=True, budget=None, figures=True,
            limits: SandboxLimits | None = None, python=None, env=None) -> SandboxResult
# SandboxResult: workdir, model_id, returncode, timed_out, seconds, evidence (dict), error,
#   .ok, .packet (EvidencePacket with absolute figure/recon paths), .tail("stderr")
# SandboxLimits(timeout, cpu_seconds=None -> timeout·threads + 60, file_size_mb=512, memory_mb=None)
sandbox.dry_run(model_source, task_dir, workdir, timeout=DRY_RUN_TIMEOUT (120 s), *,
                model_id="model", limits=None, python=None, env=None) -> DryRunResult
# DryRunResult: ok, error (for the agent), seconds, timed_out, returncode,
#   info (level, level_source; on success shape, complex, range, seconds of the forward, warnings)
```

`sandbox.dry_run` is a proposal's check (§7a, §13 v2.1) through the same machinery: the static
allow-list, then the runner with `job.json["dry_run"] = true` in its own process group, the
minimal environment with no CUDA device visible, the CPU-time and file-size limits and the
wall-clock timeout. `runner.dry_run_job` loads the file with restricted builtins and evaluates
`forward(x, p)` once on the CPU (at most `runner.DRY_RUN_THREADS` = 4 threads) with every
`PARAMS` entry at its initial value and `x` constant at `runner.start_level(PRIOR)`: the value
the field of the prior's head starts at, where an experiment's setup first evaluates the forward
before it fits the field's level (1 for `nonnegative`, `positive` and `sparse`, a stated
`init`, the midpoint of `bounded` and `binary`, the offset 0 of `unconstrained`; 0 when the head
gives none). It fails (`dry_run.json`: `ok`, `error`, the level) when the module-level code or
the forward raises (the model-file lines of the traceback), when the output is not a tensor of
the data's shape (complex outputs as stacked real and imaginary parts), holds NaN or infinite
values (counted), or does not depend differentiably on `x` (no gradient reaches it); a
non-finite gradient is a warning. It writes no evidence, recon, state or figures.

`sandbox.run` checks the static allow-list first (an invalid file never starts a process), writes
`model.py` and `job.json` into `workdir` and starts `python -m nefi.scientist.runner WORKDIR` in
its own session (process group) with a minimal environment (no credentials), `MPLBACKEND=Agg`,
no stdin and stdout/stderr captured to `stdout.txt` / `stderr.txt`; the wall-clock timeout kills
the process group. The runner lowers its own limits before it loads the model (CPU time, file
size, no core dumps; address space only when `memory_mb` is set and no CUDA device is visible).
`budget` replaces the task budget (a `BUDGET` in the model file can still lower it; without one
the task budget applies); `device="auto"` is
`NEFI_DEVICE`, else CUDA when available, else CPU. The runner:

1. loads the task (public part only) and the model file (validated again, executed with
   restricted builtins), takes σ of the data (`runner.data_sigma(task)`: the known σ, else
   nefi's estimate on all observed entries — the same for every model), and builds
   `nefi.from_forward(FunctionOperator(NuisanceForward(...), trainable=True), Measurement(y,
   mask = observed & ~holdout, noise_std = σ), shape, prior, noise, representation, budget)`.
   `NOISE = "auto"` takes the noise model the task declares, if any
   (`runner.experiment_noise`). A signal-dependent `NOISE` dict puts the per-entry σ of the
   *data* (the prediction is not known yet) into `Measurement.noise_std` and makes the data term
   the weighted least squares `mean((y − pred)² / σ²)` (`runner.weight_data_term`: nefi's
   noise-aware MSE, its weight rescaled to 1 at the initial iterate as the automatic balancing
   does, so the prior strengths stay relative to it);
2. inverts (seeded; deterministic algorithms requested); records stage stops, time, memory. The
   noise floor ends the fit once annealing has finished: nefi's Gaussian rule `RMSE ≤ τσ` for
   `NOISE = "auto"` / `"gaussian"`, for `NOISE = "poisson"` the solver callback
   `PoissonDiscrepancyStop` — the mean Poisson deviance `2[y ln(y/μ) − (y − μ)]` per fitted entry
   `≤ τ²` — and for a signal-dependent model `WeightedDiscrepancyStop` — the mean
   `(residual / σ)²` per fitted entry `≤ τ²` (nefi's own rule is switched off) — all with `τ = 1`
   and the stop reason `discrepancy`;
3. computes the **evidence packet** on the fitted and on the held-out entries; a
   signal-dependent model's χ uses the σ of the final prediction, and a hold-out of whole slices
   adds the χ of every slice along its axis;
4. writes `evidence.json`, `recon.npz` (`field`, `prediction`, `data`, `residual`, `observed`,
   `holdout`, `fit`, `sigma`, `sigma_data`, `sigma_map` (per entry, for Poisson and
   signal-dependent models), `noise_model`, `noise_params` (JSON), `holdout_kind`, `slice_axis`;
   complex data as stacked real/imag), and figures:
   `panel.png` (data | prediction | residual | reconstruction), `panel_misfit.png` (data |
   prediction | reconstruction), `residual_spectrum.png`, `fit_curve.png` (data loss per step —
   for Poisson data the mean deviance per fitted entry, for a signal-dependent model the mean
   `(residual / σ)²`, both with their noise floor 1; a loss that reaches zero or below is drawn
   as `loss − min + floor` on the log axis — and data against prediction). Data with more than
   two axes get one panel row for each of their first, middle and last slice along the leading
   axis;
5. stores the solution in `state.pt` (`runner.STATE_FILE`: the field's `state_dict`, the final
   field values `x`, the nuisance estimates in natural units, representation and prior) — what
   a later `WARM_START` starts from;
6. exits 0; any exception is captured into `evidence.json["error"]` with a short traceback of the
   model-file frames so the agent can fix the model. A process that dies (timeout, CPU limit,
   signal) gets a synthesized failure packet.

The session may write `options.json` (`runner.OPTIONS_FILE`) next to `job.json`, so
`sandbox.run` keeps its signature: `{"warm_start": {"model_id", "state", "params"}}` makes
`runner.warm_start` set every `PARAMS` entry of the same name to the source's estimate (clamped
into the new bracket) and restore the field when its `state_dict` has the same names and shapes
and reproduces the stored field to 2 % (`WARM_FIELD_TOL`; otherwise the field starts cold); with
a restored field the curriculum's annealing is switched off and its learning rate multiplied by
`WARM_LR_FACTOR = 0.3` and warmed up over the first `min(50, steps/10)` steps
(`warmup_cosine`), so the fit continues from the stored solution. nefi's noise-floor stop is
checked on the loss before a step but ends the stage after it; a restored solution that meets
the floor at once would thus leave one full optimizer step later — enough to shake a field that
fits the data to the noise level (seen in the first end-to-end runs: χ_fit 1.0 → 12) — so
`runner.stopped_at_once` restores it exactly. The warm start happens after the data-term
weighting, so a warm and a cold run of a model minimize the same objective;
`run.decisions["init"]` records what was restored. `{"budget_override": true}` makes the job
budget replace a `BUDGET` of the model file (polishing).

The runner never reads `hidden.*`. Evaluation against the truth happens outside, in `bench`.

## 6. Evidence packet

```python
@dataclass
class EvidencePacket:
    model_id: str
    ok: bool; error: str | None
    sigma: float; sigma_source: str            # "known" | "estimated (<method>)" | "poisson (...)"
    rmse_fit: float; chi_fit: float             # chi = RMSE / sigma on the fitted entries
    rmse_holdout: float | None; chi_holdout: float | None
    residual: ResidualStats                     # see below
    params: dict[str, float]                    # nuisance estimates (natural units)
    param_sensitivity: dict[str, float]         # with the field fixed, relative ±10 %; not
                                                # meaningful for parameters near zero
    field: FieldStats                           # min, max, mean, std, sparsity, tv, dynamic_range
    run: RunStats                               # steps, seconds, setup_seconds, peak_mem_mb, stop,
                                                # loss_curve, loss_steps, device, budget_steps, decisions
    n_params: int                               # number of nuisance parameters
    score: float                                # selection score, lower is better (inf when not ok)
    verdict: str                                # one line (noise-floor band, over-fit, structure, bounds)
    figures: dict[str, str]                     # name -> path (run-directory relative in a session)
    noise_model: str                            # the model's NOISE ("gaussian" for a given σ;
                                                # "affine" / "poisson_gaussian")
    n_fit: int; n_holdout: int
    params_at_bound: dict[str, str]             # name -> "min" | "max": within 5 % of an edge
                                                # (transformed coordinate)
    accepted: bool
    recon: str | None                           # recon.npz path
    noise_params: dict[str, float]              # a, b / gain, read of a signal-dependent NOISE
    sigma_data: float | None                    # σ of the data themselves (same for every model)
    holdout_kind: str                           # "random" | "slices" | "none"
    slice_axis: int | None                      # axis of a whole-slice hold-out
    chi_slices: list[dict]                      # per slice along it: index, held_out, n, chi, rmse
    # to_dict / from_dict / save / load (JSON; non-finite numbers as null),
    # agent_view(mode="full" | "misfit_only"), slice_view(), summary_row(mode),
    # failure(model_id, error)
```

The residual is `r = y − prediction` in units of σ on the fitted entries (for `NOISE="poisson"`
σ is the per-entry `sqrt(prediction)`, for a signal-dependent model the per-entry σ of the
prediction, `evidence.noise_sigma` floored at 0.1 % of its median: `evidence.sigma_map`). With
a hold-out of whole slices `chi_holdout` measures the prediction of slices the fit never saw;
`slice_chi` adds χ per slice, the verdict names the worst held-out slice, and the agent view
shows `chi_by_slice` (`slice_view()`: every held-out slice, the fitted ones up to 24 of them or
their range and the three worst; withheld in `misfit_only`). `ResidualStats`: `n`, `mean`, `std`, `skew`, `kurtosis`
(excess), `frac_beyond_3sigma`, `lag1_autocorr` (per axis, `None` for axes shorter than 4),
`low_freq_fraction` (energy below a quarter of the Nyquist frequency, radially, DC excluded),
`low_freq_white` (the same fraction for white noise on this grid), `low_freq_excess`,
`corr_with_prediction`, `variance_trend` (correlation of `|r|` with the prediction),
`edge_ratio` (mean `r²` on the 10 % strongest prediction gradients over the rest),
`by_prediction` (mean and rms of `r` per prediction quintile) and

`structure_score = 1 − (1 − a)(1 − b)`, with `a = clip(max_axes |lag1| − 2/sqrt(n_pairs), 0, 1)`
(the lag-1 term minus its white-noise 2σ band) and `b = clip((f − f_white)/(1 − f_white), 0, 1)`.

Selection score: `score = |log chi_holdout| + 0.5 * structure_score + 0.02 * n_params`
(with `chi_fit` when there is no hold-out). Accept when `0.8 <= chi_holdout <= 1.25` and
`structure_score < 0.15`. The verdict reports χ with the noise-floor bands of `quick_report`
(wider when σ is estimated). The agent sees the numbers and the figures (as images) and may still
propose a more parsimonious model. The best model (`best_packet(packets, mode)`, which returns
the packet and the rule that chose it; `rank_packets` orders the comparison) is the accepted
model with the lowest score, else the lowest score.

With `evidence="misfit_only"` the agent view drops `chi_holdout`, `rmse_holdout`, `residual`,
`score`, `accepted` and the full verdict, and only `panel_misfit.png` is shown. The session
respects the mode everywhere an agent can look: the printed packets, `compare`, `finish` and the
status lines, `notebook.md` (`agent_view`), `transcript.jsonl` (the agent view and the path of
the packet), `session.json` (no score or acceptance) and `figures/` (data thumbnails and
`v{k}_panel_misfit.png`; the full-evidence figures go to `evidence/figures_full/`). The best
model the agent sees is then the one whose χ_fit is closest to 1 (`misfit_rank`: `|ln χ_fit| +
0.02·n_params`). Everything is still computed and stored for the benchmark in
`evidence/v{k}.json`, `experiments/` and `outcome.json`, which `PROTOCOL.md` tells the agent not
to read.

## 7. The loop

```
Scientist(task, backend, config).run() -> Outcome

INSPECT      tool: inspect_data            -> stats, histograms, spectra, thumbnails (images)
HYPOTHESIZE  tool: propose_model(source)   -> ModelSpec or validation errors (retry ≤ 3)
EXPERIMENT   tool: run_experiment(model_id | model_ids) -> EvidencePacket(s) (+ images)
             tool: polish_model(model_id, budget, restarts) -> best run + spread of estimates
ANALYZE      tool: screen_residual(model_id, candidates) -> ranked corrections (no experiment);
             the model reads the evidence and either calls propose_model again (REVISE) or finish
FINISH       tool: finish(model_id, summary, discovered_physics)
```

The tools map one-to-one onto the steps of a `Session` (§7a); the loop only holds the
conversation. `ToolBox.schemas()` leaves `screen_residual` out of a `misfit_only` session (it
reads the residual structure and the hold-out). Budgets: `max_rounds` (default 6), `max_tokens`
(all tokens of the run), `max_wall_clock`, `max_turns` (default `4·max_rounds + 12`). When the
experiments are spent, or the best model is accepted and the last revision — the last
experiment, every model of the last call that ran several, or a polish — improved the best score
by no more than 2 % (full evidence only: in `misfit_only` the rule would reveal the withheld
evidence), the loop appends a request to finish and allows one more turn in which only `finish`
is accepted; after a converged request with experiments left, `polish_model` is accepted in that
turn too, and a polish earns one more turn to finish (`prompts.finish_request(reason,
polish=True)`). More than
`max_validation_retries` (3) invalid proposals in a row, three consecutive turns without a tool
call, a refusal, or an exhausted budget end the run. Stop reasons: `finished`, `converged`,
`rounds`, `invalid_models`, `no_tool_call`, `refusal`, `token_budget`, `wall_clock`,
`max_turns`, `backend_error: …`, `interrupted`. After every tool round a status line is appended
to the tool results: experiments used and the best model so far with the rule that chose it
(`[status] experiments used: 2 of 6; best so far: v2 (score 0.222, accepted; rule: lowest score
among the accepted models)`; with misfit-only evidence `best so far: v2 (χ_fit 1.010; rule: χ_fit
closest to 1 …)`). The task prompt states the experiment time limit, the evidence mode and whether
figures are on. The conversation is append-only: the
system prompt (static, task-independent) and the tool definitions never change and assistant
turns are appended verbatim (thinking blocks included), as preserved thinking and prompt caching
require. Every step appends to `transcript.jsonl` and `notebook.md`.

```python
@dataclass
class ScientistConfig:
    model: str = "claude-opus-5-5"; max_rounds: int = 6; images: bool = True
    evidence: str = "full"        # | "misfit_only"
    temperature: float | None = None   # sent only when set: current models reject sampling params
    seed: int = 0; device: str = "auto"; holdout: bool = True
    effort: str | None = "high"   # output_config.effort of the model
    budget: str | int | None = None    # replaces the task budget of each experiment
    max_tokens: int | None = None; max_wall_clock: float | None = None
    max_output_tokens: int = 32000; experiment_timeout: float = 900.0
    max_validation_retries: int = 3; improvement_stop: float = 0.02; max_turns: int | None = None
    out: str = "runs/scientist"   # run directories out/<task>/<timestamp>/
    run_dir: str | None = None    # exact run directory
    memory_mb: float | None = None
    dry_run: bool = True          # SessionConfig.dry_run (§7a)

Scientist(task: Task | str | Path, backend: LLMBackend | None = None,
          config: ScientistConfig | None = None).run() -> Outcome
run_task(task, backend=None, config=None, **overrides) -> Outcome

@dataclass
class Outcome:                    # outcome.json; defined in session.py, re-exported by loop.py
    task: str; run_dir: Path; driver: str      # "api" | "external"
    backend: str | None; stop_reason: str
    best_model_id: str | None; best_source: str | None; best_evidence: EvidencePacket | None
                                  # the accepted model with the lowest score, else the lowest
    accepted: bool; finish: dict | None        # {"model_id", "summary", "discovered_physics"}
    packets: list[EvidencePacket]; models: dict[str, dict]   # registry of proposed models
    rounds: int; max_rounds: int; usage: Usage
    seconds: float                # since the session was initialized
    compute_seconds: float        # the inversions themselves
    config: dict; created: str; finished: str | None
    notebook_path: Path; transcript_path: Path
    agent_model: str | None       # model id of the API agent, or the name given to the session
    active_seconds: float = 0.0   # wall-clock time of the experiments (sandbox start to evidence;
                                  # a call that ran several models counts once)
    agent_seconds: float | None = None   # the agent's first command to the end of the session
    polished: dict = {}           # model_id -> polish summary; packets hold a polished model's
                                  # best polish run, so evaluation uses the polished evidence
    # .best_recon, .chosen_model_id, .evidence_mode, .path(rel), summary(mode=None) (respects the
    # evidence mode), to_dict(), save(), Outcome.load(path_or_run_dir) (older outcome.json files
    # get the two timing fields from session.json / transcript.jsonl)
```

The ablations in §9 are config flags, nothing else.

## 7a. Sessions: the run directory both drivers share

`Session` (session.py) persists one investigation and implements the steps of the protocol;
`Scientist` drives it through a language model, an external coding agent through the
`nefi scientist-session-*` commands, and both produce the same run directory:

```
RUN_DIR/ session.json  PROTOCOL.md  task/ (task.yaml, data.npz only)  models/v1.py
         evidence/v1.json  figures/ (data_*.png, v1_panel.png, ...)  experiments/v1/ (sandbox,
         recon.npz, state.pt, options.json)  drafts/  notebook.md  transcript.jsonl  outcome.json
         evidence/figures_full/ (misfit-only sessions: v1_panel.png, v1_residual_spectrum.png, ...)
         screens/v1.json (residual screens)  evidence/v3_polished.json, v3_polish.json and
         experiments/v3_polish/seed{s}/ (a polish)  figures/v3_polished_panel.png, ...
```

```python
Session.create(task: Task | str | Path, run_dir, config: SessionConfig | dict | None = None, *,
               driver="external", backend=None, meta=None, agent_model=None) -> Session  # idempotent
Session.open(run_dir) -> Session
session.inspect() -> dict                         # statistics (+ frames) + figures/data_*.png
session.propose(source, note=None, *, dry_run=None) -> ProposeResult
                                                  # ok, model_id, spec, errors, duplicate_of, dry_run
session.experiment(model_id, timeout=None) -> ExperimentResult   # packet, cached; .view(mode);
                                                  # timeout can only lower experiment_timeout
session.experiments(model_ids, timeout=None, *, parallel=True) -> list[ExperimentResult]
                                                  # ≤ 3 models, one experiment each; .batch
session.screen(model_id, candidates=None) -> dict # residual screen (no experiment; screens/)
session.polish(model_id, *, budget="thorough", restarts=2, timeout=None, parallel=True)
                                                  # -> PolishResult(packet, summary, cached)
session.packet(model_id, *, polished=True)        # the polished evidence when there is one
session.compare(model_ids=None) -> dict           # models (best first), best, best_rule, ...
session.finish(model_id, summary, physics, *, stop_reason="finished", usage=None,
               agent_model=None) -> Outcome
session.close(stop_reason, *, usage=None) -> Outcome      # without a finish
session.converged(improvement=0.02) -> bool; session.status_line() -> str
session.best_id() -> str | None                   # the best model on the full evidence
session.best_model(mode=None) -> (model_id, rule) # as the agent may see it (session's mode)

@dataclass
class SessionConfig:
    max_rounds: int = 6; evidence: str = "full"; images: bool = True; holdout: bool = True
    seed: int = 0; device: str = "auto"; budget: str | int | None = None
    experiment_timeout: float = 900.0; memory_mb: float | None = None
    dry_run: bool = True          # dry-run the forward of every new model file at proposal
```

`propose` checks the file statically and then, for a file that is new (not identical to a
registered one) and whose `WARM_START` names a registered model, runs its dry run
(`sandbox.dry_run`, §5) outside the session lock, in a scratch directory outside the run
directory (`$TMPDIR/nefi-dry-run-<run name>-…`, removed afterwards), with the limit
`min(DRY_RUN_TIMEOUT, experiment_timeout)` and the session's `memory_mb`. A failure rejects the
proposal like a static error (`errors = ["dry run: …"]`, an invalid proposal that counts toward
`max_validation_retries`); the dry run uses no experiment and adds no entry to `experiments`.
`ProposeResult.dry_run` (`session.dry_run_view`: `ok`, `field_level`, `level_source`,
`output_shape`, `output_range`, `forward_seconds` or `timed_out`, `seconds`) is printed, stored
in the model's entry of `session.json` (`"off"` without a dry run) and in the rejected
proposal's record, and the notebook names it; its warnings join the spec's. `dry_run=False`
(`--no-dry-run`) skips it for one call, `SessionConfig.dry_run = False` (`session-init
--no-dry-run`, `ScientistConfig.dry_run`) for the session; a `session.json` written before the
setting existed re-opens with the default.

Every step is idempotent (an identical file gets its existing id, a model runs once, finishing
twice with the same arguments returns the same outcome), state is written atomically, mutating
steps hold a file lock, and paths stored in the run directory are relative to it. Model ids are
`v1, v2, …` (`"1"`, `"model_v1"`, `"v1.py"` are accepted). `Session.create` copies only the
public task files and writes `PROTOCOL.md` (the system prompt, the command mapping, the
session's experiment time limit, evidence mode and figure setting, and the task prompt). The
first agent command after `create` is recorded, so `agent_seconds` measures the agent's work
even when a session was prepared long before. The protocol for external agents is
`docs/scientist/agent_protocol.md`.

## 8. LLM backend

```python
class LLMBackend(Protocol):
    name: str
    def complete(self, *, system: str, messages: list[dict], tools: list[dict],
                 max_tokens: int) -> Completion

@dataclass
class Completion:
    content: list[dict]           # assistant blocks, appended to the conversation unchanged
    tool_calls: list[ToolCall]    # ToolCall(id, name, input)
    text: str; thinking: str      # joined text blocks; summarized reasoning
    stop_reason: str | None; usage: Usage; model: str | None
    stop_details: dict | None; request_id: str | None

@dataclass
class Usage:                      # accumulated with .add(); .total_tokens
    input_tokens; output_tokens; cache_read_input_tokens; cache_creation_input_tokens
    requests; cost_usd            # estimate from list prices per model
```

Messages, tools and blocks use the Anthropic Messages format. `AnthropicBackend(model,
effort="high", thinking_display="summarized", cache_system=True, cache_messages=True,
fallbacks="default", temperature=None, max_retries=6, timeout=900.0, client=None)` streams
Messages API requests with tool use and base64 image blocks (downscaled to ≤ 768 px wide), a
cache breakpoint on the system block plus top-level automatic caching of the conversation,
adaptive thinking, `output_config.effort`, server-side refusal fallbacks
(`server-side-fallback-2026-07-01`, disabled automatically when the account rejects them; blocks
of a declined attempt before a `fallback` block are neither echoed nor executed), retries with
exponential backoff and `retry-after` on 408/409/429/5xx/529 and connection errors, and usage
accounting per attempt (`usage.iterations`) with a cost estimate. Forced `tool_choice` is never
used (current models reject it); `temperature` is sent only when set. The API key is read from
`ANTHROPIC_API_KEY` only. `MockBackend(script=None)` replays scripted steps (`{"tool", "input",
"text"}`, a list of them, or text only; `"$last"`, `"$best"`, `"$params"` resolve from earlier
results; the built-in script tests the literal camera model and then blur + gain + offset) and
jumps to its `finish` step when the loop asks for it. `ReplayBackend(path)` replays the
`llm_response` events of a `transcript.jsonl`. `make_backend(model, mock=..., replay=...)` builds
one from CLI-style options. Nothing is written to disk except run directories (which never
contain the key).

## 9. Hidden-physics benchmark

Each task is generated by `bench/tasks.py` from a seed and saved with `Task.save`. The brief
describes the instrument *as a user would*, omitting one mechanism that the data generator includes
(the hidden physics). Data are simulated on a finer grid / with an independent simulator where an
instance provides one (inverse-crime guard), then downsampled and noised.

| task | unknown | brief says | hidden mechanism | nuisance truth |
|---|---|---|---|---|
| `camera_blur` | 2-D fluorescence image | pixel values are proportional to emission | Gaussian PSF + gain + offset | σ = 1.8 px, gain 1.3, offset 0.05 |
| `camera_saturation` | 2-D image | linear camera | tanh saturation | scale 1.5 |
| `poisson_counts` | 2-D image | photon counts (low) | Poisson noise (needs `NOISE="poisson"`) | mean 8 counts |
| `nv_background` | sparse spin density | NV noise spectra (standoff given) | constant background rate + gain | Γ_bg, gain |
| `thermal_psf` | diffusivity map | surface temperature movie (heat solver provided via nefi) | camera PSF + emissivity gain | σ = 1.2 px |
| `ct_transmission` | attenuation map | 16-view "sinogram" | Beer–Lambert: data are transmitted intensities I₀·exp(−∫μ) | I₀ |
| `holography_distance` | phase object | in-line hologram | unknown propagation distance | z |
| `deconv_wrong_width` | 2-D image | PSF width 1.0 px (wrong) | true width 2.4 px | σ |

A brief that hands the agent a nefi operator states its exact call and the shape it returns
(`RADON({"mu": mu})  # ... shape (16, 48)`); the generator keeps these lines as
`meta["code_examples"]` and the tests run them as written. Widths are stated in pixels of the
data grid: the generators blur on the 2× grid with the same physical width, which a model on
the data grid reproduces (checked to float precision for `camera_saturation`).

Scoring (`bench/evaluate.py`), all automatic:

- `psnr`, `ssim` of the best reconstruction vs the hidden truth; `psnr_gain` over the literal
  baseline; `oracle_gap` = PSNR(oracle) − PSNR(agent).
- `fit_ok`: `0.8 <= chi_holdout <= 1.25` of the accepted model.
- `predictive_chi` (and `predictive_rmse`): RMS of `(data − prediction) / σ` over the held-out
  entries with a σ that no model chooses (`evaluate.reference_sigma`: the task's declared noise
  model on the data, else its known σ, else the runner's estimate), read from `recon.npz`; for a
  whole-slice hold-out the reference-free measure of predicting unseen data. `chi_holdout` uses
  the model's own noise model, which a signal-dependent `NOISE` sets; `predictive_chi` cannot be
  moved by a model's noise declaration. `None` for a method without a prediction.
- `mechanism`: task rubric on the accepted model: parameter within tolerance (e.g. σ within 25 %)
  and a structural check on the source (`ast`: presence of a convolution / exp / tanh / propagation
  distance as a parameter), returning `recovered | partial | missing`.
- cost: rounds, experiments, input/output tokens, `agent_seconds` (first command to finish),
  `active_seconds` (wall-clock time of the experiments) and `compute_seconds` (the inversions).

Conditions: `literal` (brief-only forward, no agent), `oracle` (true forward), `scientist`
(`max_rounds=6`; 12 on a real-instrument task), `real_scientist` (`max_rounds=12`), `one_shot`
(`max_rounds=1`), ablations `no_images`, `misfit_only` (evidence without hold-out and residual
structure), the human baselines of the real tasks (§9a), and models {Opus 5.5, Sonnet 5.5}; 3
seeds. `campaign.condition_settings(condition, max_rounds, real=, real_max_rounds=)` gives the
session settings; `grid` skips a human baseline on the tasks it does not apply to
(`campaign.applies`). `bench/campaign.py` runs the grid with `--shard i/n`, writes `results.csv`
(with `predictive_chi`, `predictive_rmse`, `holdout_kind`) and the markdown tables of the report.
`scientist-bench --max-rounds N` sets both budgets; without it the configuration's `max_rounds`
(6) and `real_max_rounds` (12) apply.

### 9a. Real instrument data

A real-instrument task is built from a recording read from `$NEFI_DATA` (never downloaded;
`tasks.data_root`, `tasks.data_available`). Its data are prepared only as every user would
(window, binning, frame subset), its brief describes the experiment, and nothing is planted.
The hidden part holds what the dataset provides and no truth parameters: `mechanism = "real
instrument; not planted"`, `rubric = {"real": True, "metrics": key, "structure": [...]}` (the
structural checks only record mechanisms; kinds `call`, `param_name`, `constant`, `string`,
`keyword`, `bc_lateral`, `any`), the literal model and, as `oracle_source` (also
`hidden.extra["reference_source"]`, formerly `"expert_source"`), a hand-built reference model,
which the reports label `reference`. Real tasks are registered but kept out of `TASK_NAMES`
(`REAL_TASK_NAMES`), so the default grid and the tests do not need data. Their public meta says
`real_data: True`, and the task prompt then adds a paragraph: nothing was planted, the model
is scored against the methods practitioners publish for such data on the predictive hold-out and
the dataset's labels, and beating them is the goal (no mechanism is named).

The hold-out of a real task is whole slices: every 6th projection of a CT task (views 3, 9, …,
117: 20 of 120; `tasks.REAL_CT_HOLDOUT`) and frames 2, 6 and 10 of the thermography task
(3 of 12), so `chi_holdout` and `predictive_chi` measure the prediction of projections or
frames no fit saw. Agent conditions get 12 experiments on a real task.

| task | public name | data | unknown | scored by |
|---|---|---|---|---|
| `real_pvc_thermography` | `flash_thermography_plate` | PVC-Infrared sequence Z_005: 12 raw-count frames (0–36 s after the flash), 32 × 32 data pixels of an 86 mm window | unitless diffusivity, 32 × 32 × 16 | `pvc_defects`: 2-D defect IoU / Dice / holes found against the dataset mask (App. H.3 projection) |
| `real_walnut_ct` | `microct_walnut` | FIPS walnut (Hämäläinen et al. 2015, arXiv:1502.04064): raw detector readings of 120 fan-beam projections, 2296 pixels averaged into 164 bins | μ (1/mm), 164 × 164 | `ct_support`: PSNR / SSIM / RMSE inside the object support after a non-negative gain, against the dataset's FBP1200 (1200 projections) scaled to 1/mm |
| `real_lotus_ct` | `microct_lotus` | FIPS lotus root (Bubba et al. 2016, arXiv:1609.07299): every third of 360 log-transformed projections, 2240 pixels averaged into 140 bins | μ (1/mm), 128 × 128 | `ct_support` against a TV reconstruction from all 360 projections (`tasks.lotus_reference`) |

The CT briefs hand over `nefi.physics.fanbeam.FanBeamOperator` (ray-driven fan-beam
projector for a flat detector, differentiable in μ and in a detector shift, an angle offset and
a detector tilt; `at_resolution` keeps the detector) with the nominal geometry, and state
neither the transmission law, the open-beam or air level, a dark level, beam hardening nor the
centre of rotation. Their reference models are `baselines.reference_source(task)` (the same text
as `oracle_source`; `expert_source` is the former name).

**Human baselines** (`bench/human.py`, fixed conditions run by `run_campaign` and `collect` on
the tasks of their family, `human.human_baselines_for(task)`): published methods, run as
published on the fitted entries only and never tuned against the labels, scored like the
agents' models (`run_human_baseline(name, task, out_dir, seed, budget=, device=)` writes
`experiment/{evidence.json, recon.npz, method.json}`; `method.json` holds the definition, the
citation and every value the method chose).

| condition | task family | method |
|---|---|---|
| `fbp` | CT | fan-beam FBP (ramp filter, flat detector; Kak & Slaney 1988, §3.4.2) of the log-transformed data (readings: `m = log(I0 / reading)`, `I0` the largest fitted reading as in the walnut dataset's `m`; exported projections as they are), nominal geometry, trapezoidal angular weights for the views that remain |
| `tikhonov` | CT | `(AᵀA + αI) μ = Aᵀm`, α = 10, conjugate gradients from zero with MATLAB `pcg` defaults (≤ 20 iterations, tolerance 1e-6): the datasets' scripts (`example.m`, `Lotus_Tikhonov.m`) with the nominal projector |
| `tv_nominal` | CT | `min_{μ≥0} ½‖Aμ − m‖² + λ TV(μ)`, nominal projector, no calibration, Chambolle–Pock (2011) iterations; λ by hold-out cross-validation inside the fitted projections (every 5th validates) on a half-decade grid around a data-derived scale |
| `nefty_app_h` | thermography | the task's `hidden.extra["app_h_source"]`: NeFTY App. H as published (offset + gain × the front face for a uniform flash, Robin back face, zero-flux in-plane boundaries), inverted by nefi |
| `ppt` | thermography | pulsed phase thermography (Maldague et al. 2002; Ibarra-Castanedo & Maldague 2004): DFT phase of the fitted frames interpolated onto 1 s, contrast against the median pixel at 0.01–0.5 Hz, depth `1.82 sqrt(α / (π f))`, mask at 2 robust σ |
| `tsr` | thermography | thermographic signal reconstruction (Shepard et al. 2002, 2015): 5th-order log-log polynomial per pixel over the fitted frames from 1 s on, rise above an ambient level fitted with the semi-infinite law up to 15 s, depth `1.8 sqrt(α t_peak)`, mask at 2 robust σ |

The CT methods predict every projection through the nominal projector (readings as
`I0 exp(−Aμ)`), so they have a predictive χ; PPT and TSR give a mask and depths but no
prediction, lifted to a diffusivity volume (`depth_to_alpha_volume`, the defect 50× below the
bulk over 15 % of the thickness) that the App. H.3 projection maps back to exactly their mask.
`nefi/baselines/thermography.tsr` takes explicit `times` for unevenly spaced frames.

`evaluate` dispatches a real task to the metric registered under its key
(`evaluate.register_real_metric`; `REAL_METRICS`), skips PSNR against a truth unless that metric
returns one, sets `mechanism = "real"` and lists `mechanisms_present`; a human baseline's result
carries its `method`. `campaign.report` puts real tasks in their own tables: every condition
(`oracle` shown as `reference`, with the predictive χ) and the `human_baselines` table (the
fixed conditions with their definitions and citations; `campaign.human_baselines_table`).
`results.csv` gains the columns `mechanisms_present`, `iou_2d`, `dice_2d`, `precision_2d`,
`recall_2d`, `defects_detected`, `defects_total`.

## 10. CLI

Flat commands, declared once in `nefi/cli.py` for both front-ends (argparse and typer), with
the implementations in `nefi/scientist/cli.py`:

```
nefi scientist-run TASK_DIR [--model M] [--rounds N] [--out ROOT | --run-dir DIR]
                   [--mock | --script FILE | --replay TRANSCRIPT] [--no-images]
                   [--evidence full|misfit_only] [--budget B] [--seed S] [--device D]
                   [--no-holdout] [--effort E] [--max-tokens N] [--max-wall-clock S] [-v]
nefi scientist-make-task NAME --out DIR [--seed]        # generate a benchmark task directory
nefi scientist-bench [--tasks a,b] [--conditions ...] [--models ...] [--seeds 3] [--shard i/n]
                     [--max-rounds N] [--mock] [--size default|tiny] [--budget B]
                     [--prepare | --collect [--transfer]] [--agent-model NAME] --out DIR
nefi scientist-report RESULTS_DIR                        # tables + figures
nefi scientist-transfer RUN_DIR [--task NAME|DIR] [--out DIR] [--per-scan a,b|all] [--device D]
                        [--budget B] [--seed S] [--size S] [--timeout S]   # transfer test (§13)

nefi scientist-session-init TASK_DIR --out RUN_DIR [--rounds N] [--budget B] [--seed S]
                            [--evidence full|misfit_only] [--device D] [--no-holdout] [--timeout S]
                            [--agent-model NAME] [--no-images] [--no-dry-run]
nefi scientist-session-inspect RUN_DIR
nefi scientist-session-propose RUN_DIR MODEL_FILE [--note "hypothesis"] [--no-dry-run]
nefi scientist-session-experiment RUN_DIR v1 [v2 v3] [--parallel] [--timeout S]
nefi scientist-session-screen RUN_DIR v1 [--candidates blur,slices,...]
nefi scientist-session-polish RUN_DIR v3 [--budget thorough] [--restarts 2] [--timeout S]
                              [--sequential]
nefi scientist-session-compare RUN_DIR
nefi scientist-session-finish RUN_DIR v1 --summary "..." --physics "..." [--agent-model NAME]
```

The model ids of `session-experiment` are positional (one to three; comma-separated lists are
split too): a `multiple` positional `Opt` becomes `nargs="+"` in argparse and a `list[str]`
argument in typer.

`--mock` runs the built-in script and needs neither a key nor the anthropic package; `--script`
loads a JSON/YAML mock script. The benchmark commands lazily import
`nefi.scientist.bench.commands` and call, positionally,

```python
make_task(name: str, out: str, seed=0) -> str
bench(tasks: list[str] | None, conditions: list[str] | None, models: list[str] | None,
      seeds: int | None, shard: str | None, out: str, max_rounds: int | None, mock: bool,
      *, size=None, budget=None, prepare=False, collect=False, agent_model=None,
      transfer=False) -> str
report(results_dir: str) -> str
transfer_cmd(run_dir: str, task=None, out=None, per_scan=None, device=None, budget=None,
             seed=None, size=None, timeout=None) -> str   # JSON of transfer.json; per_scan "a,b" | "all"
```

(comma-separated options arrive as lists, `None` when not given; the returned text is printed).
When the module cannot be imported the command prints a clear error and exits 2. The session
commands print JSON (`compare` and `screen` add a markdown table), never prompt or colour their
output, are idempotent, and exit 0 (success), 1 (rejected model file / failed experiment /
every polish run failed) or 2 (refused).
They print only what the session's evidence mode shows (`Outcome.summary()` follows it).
`session-init --timeout` sets the wall-clock limit of every experiment and `--no-images` records
that figures are off; the `--timeout` of `session-experiment` can only lower the limit.
`--no-dry-run` of `session-init` turns the proposal's dry run off for the session, that of
`session-propose` for one file (exit code 1 for a file the dry run rejects).

## 11. Safety and reproducibility

Agent code runs only inside the sandbox subprocess; the static allow-list is checked before any
execution and the runner executes the file with restricted builtins and an import guard. Limits:
wall clock (process-group kill), CPU time, output size, no core dumps, and address space on
CPU-only machines when `memory_mb` is set (never with CUDA: it breaks the driver). The runner's
environment is an allow-list (no API keys, tokens or cloud credentials) and its working directory
is the experiment directory. These layers are defence in depth for model-written code, not a jail
for hostile code: campaigns run under an account without access to secrets. Transcripts, model
files, evidence and figures are kept per run, so every number in a report maps to a run directory
and a seed. Keys are never logged.

## 12. Testing

Unit tests (CPU, seconds; `tests/test_scientist_core.py`) cover: `model_spec.validate` (accepts
the examples, rejects I/O, exec, unbounded params and 20 other violations), the bounded
reparameterization, the 5 % bound tolerance and the runtime import guard, sandbox limits
(timeout, error capture, invalid files never run), evidence statistics on synthetic residuals
(white vs structured, edges, gain, Poisson), the best-model rules and status lines, per-slice
statistics and multi-row panels of multi-frame data, the Poisson discrepancy stop and the
shifted log axis of a negative loss, task save/load round trip with the hidden part in separate
files, the loop with `MockBackend` end-to-end on a 16×16 blur task, a session driven through the
CLI commands, a misfit-only session whose printed output, notebook, transcript, `session.json`
and `figures/` hold no withheld field or figure (while `evidence/` and `outcome.json` keep the
full evidence and the timing fields), the `scientist-run --mock` command, and the Anthropic
backend's requests, retries and parsing against a fake client. Rubric checks, the operator calls
stated in briefs, the PSF width of `camera_saturation` and campaign table assembly (with the
timing columns) are tested with the benchmark. `tests/test_scientist_noise_holdout.py` covers the
signal-dependent `NOISE` dicts (validation, the weighted data term and its discrepancy stop, χ
with σ of the prediction, a task's declared noise model as hint and `"auto"` default), the
whole-slice hold-out (description, per-slice χ in packet and agent view, the runner), the
real-data paragraph of the task prompt and the predictive χ;
`tests/test_scientist_human_baselines.py` runs every human baseline on small synthetic fan-beam
scans and a synthetic flash recording, the CG / TV / angular-weight building blocks, the round
budgets and grid of the campaign, and a campaign of the fixed conditions with its
`human_baselines` table. `tests/test_scientist_transfer.py` covers the transfer test: the
`per_scan` flags and frozen parameters (they stay put whatever the optimizer does), the
projector re-aimed at new angles, the walnut's second recording from a synthetic dense scan, the
prediction-only mode on a synthetic fan-beam scan with views the task never used (through the
sandboxed prediction step, for a model file and a direct method), a re-inversion that keeps the
instrument parameter and refits the per-scan one, the result table and columns, and `collect
--transfer` with `scientist-transfer` on a synthetic campaign.
`tests/test_scientist_workflow_v2.py` covers workflow v2 (§13): screening ranks a planted global
gain and offset, a Gaussian blur (and its width), a per-frame drift on held-out frames (in the
basis of `per_slice_drift`), a sub-pixel shift and a Beer–Lambert map first, names nothing on
white noise, and survives NaNs, masks and a per-entry σ; the mechanism blocks (values, bounds,
gradients, mass conservation, the FFT path, padding modes); the allow-list (`from
nefi.scientist.mechanisms import …` passes, the rest of the package does not, `WARM_START`
validation) and a model file using the blocks; parallel experiments (concurrent, one experiment
each, refused as a whole, cached on repeat, the GPU fallback of `parallel_plan`), the API tool
with a list, screening and polishing through the commands and the API, the loop's polish after
convergence, a misfit-only session (no screen, nothing withheld printed), and warm starts through
the real runner (the restored field continues from the source's loss; a different
representation restores only the parameters) with their refusals, and v2.1: the dry run at
proposal (forwards that return NaN, ±inf, the wrong shape, raise or detach the field are
rejected with the reason, a valid one is accepted, no experiment or scratch directory is left,
`--no-dry-run`, a session without dry runs, an older `session.json`), the start level of the
prior heads, the polish rows' stop reasons with a restored best state, and the sharpening
wording of a negative blur. `tests/test_core_solver.py` checks that an early stop ends in the
state with the lowest measured data loss (a kick to the parameters after a good fit) and
`tests/test_performance.py` that the batched solver restores the same state as the sequential
one. Benchmark runs are not tests.

## 13. Workflow v2: finding forward models beyond the hand-built ones

The first campaigns showed that one experiment per revision, a single global noise level and a
fixed step budget leave two gaps: agents explore mechanisms one at a time and greedily, and they
stop where the optimizer stops rather than where the physics does. Workflow v2 adds, within the
same contract (implemented; each step is a tool of the API loop and a `scientist-session-*`
command, logged in the notebook and the transcript like the others):

- **Residual screening without an experiment** (implemented: `screening.py`;
  `nefi scientist-session-screen RUN_DIR vK [--candidates blur,slices,…]`, tool
  `screen_residual(model_id, candidates)`, `Session.screen`). The stored residual, prediction,
  masks and σ of an experiment (`recon.npz`) are fitted by weighted linear least squares (weights
  1/σ² of the experiment's noise model, NaN- and mask-safe, closed form, well under a second on
  task-sized data) with the field fixed, one family at a time: `gain_offset`; `poly2`, `poly3`
  (a response polynomial, reported for `affine_response(bounded_polynomial(…))`);
  `slices_axis{a}` (a gain and an offset per slice along every axis — views, frames, rows,
  detector bins; slices without signal get an offset only, held-out slices interpolated
  coefficients); `drift_poly`, `drift_fourier` (gain and offset drifting along the slice axis,
  in the basis of `per_slice_drift`); `blur` and `blur_last` (`α·(G_σ ∗ p − p)` over the image
  axes or the last axis, σ = 0.5 … 3 px chosen on the fitted entries); `scatter` (a wide
  Gaussian halo, 1/16 … 1/4 of the image); `offset_surface`, `gain_surface` (degree-2 surfaces);
  `shift`, `shift_drift` (first-order sub-pixel shifts, constant or drifting with the slice
  index); `lag` (a fraction of the previous slices); `support_hull`, `support_rows`,
  `support_radius` (the prediction outside the object's convex hull, its extent along each line,
  or a band around the centre of the last axis — for projections the reconstruction disc —
  rescaled); and
  `beer_lambert` (an exponential or logarithmic map between prediction and data, the dark level
  on a grid). Every candidate includes a global offset. Reported per candidate: the share of the
  residual energy removed on the fitted and on the held-out entries (coefficients fitted without
  the latter: the honest number), its noise `holdout_se = 2·sqrt(k / (n_fit·n_hold)) / χ_hold`
  (the cross term of the coefficients' noise with the held-out residual), the chance level
  `k / n_fit`, χ after the correction, the share of the removable misfit (`1 − 1/χ²`), the
  coefficients in natural units and a one-line summary. The ranking subtracts `holdout_se` and
  0.01 % per coefficient from the held-out share (without a hold-out: the fitted share minus the
  chance level), so a flexible family must beat a simple one by more than it can by chance;
  `best` is named only above 1 %. When the fitted residual is near the noise level (χ_fit ≤ 1.15)
  and the held-out one is not (χ_holdout ≥ max(1.25, 1.3·χ_fit)), the result carries a `warning`:
  the field has absorbed the missing physics on the fitted entries, where the coefficients are
  fitted, so the screen under-states it (a missing blur on a free field is the typical case, as
  the first end-to-end runs showed). The result is stored in `screens/` and repeated on request;
  it uses no experiment, and a `misfit_only` session refuses it (it reads the residual structure
  and the hold-out). The caution travels with every result: a screen is evidence, not a model.
- **Mechanism atlas** (implemented: `prompts.ATLAS`, rendered into the system prompt and
  `PROTOCOL.md`, and in `agent_protocol.md`). Per instrument family — X-ray CT, optical and
  fluorescence cameras, thermography, in-line holography, NV sensing — the standard
  non-idealities with their residual signature, the screening candidates that test them and the
  block or parameter that models them. Generic: no task, dataset or value is named
  (`tests/test_scientist_workflow_v2.py` checks that every candidate and block it names exists).
- **Mechanism blocks** (implemented: `mechanisms.py`, importable by model files —
  `model_spec.MECHANISMS_MODULE`). `affine_response`, `bounded_polynomial`, `per_slice_drift`
  (with `drift_basis`), `separable_gaussian_blur`, `scatter_kernel` (FFT above 64 taps),
  `support_mask`, `saturation`, `beer_lambert`, and the noise helpers `affine_noise`,
  `poisson_gaussian_noise`, `affine_noise_from_levels`, `poisson_gaussian_from_levels`
  (`inspect` reports the fitted `NOISE` dicts as `noise.by_level_fits`). All differentiable,
  device- and dtype-following, with deterministic padding (slicing, not CUDA's replication pad);
  the cheat sheet lists them in a table (`prompts.BLOCK_TABLE`).
- **Candidates in parallel** (implemented: `nefi scientist-session-experiment RUN_DIR v4 v5 v6
  --parallel`, tool `run_experiment(model_ids=[…])`, `Session.experiments`). Up to three models
  per call, one experiment each, in separate sandbox subprocesses on threads that only wait;
  `parallel_plan` runs as many at a time as the free GPU memory (`nvidia-smi`, honouring
  `CUDA_VISIBLE_DEVICES`; no CUDA context in the session process) holds at 1.3 × the largest
  peak memory of the session's experiments plus 800 MB (2.5 GB before the first), so a busy GPU
  falls back to one at a time; on the CPU one per 8 cores. The call is refused as a whole when it
  asks for more experiments than are left, and the batch (`id`, `slots`, `reason`, `seconds`)
  is recorded in each entry, the transcript (`experiment_batch`) and the notebook; a batch's
  wall-clock time counts once in `active_seconds`, and `converged` treats a batch as one
  revision.
- **Warm starts and polishing** (implemented). `WARM_START = "v3"` (§4, §5): the runner stores
  `state.pt` after every successful experiment, and the session passes the source's state (the
  polished run when the source was polished) and estimates in `options.json`; refused before
  anything runs when the source has not run successfully or runs in the same call.
  `nefi scientist-session-polish RUN_DIR vK [--budget thorough] [--restarts 2] [--timeout S]
  [--sequential]`, tool `polish_model(model_id, budget, restarts)`, `Session.polish`: one
  experiment that reruns a model that ran successfully with the longer budget (the model's
  `BUDGET` does not apply; each run's wall-clock limit grows with the step ratio) from the
  session seed and `restarts` more (the first run keeps `WARM_START`, the restarts start cold,
  so the spread measures the optimization path), concurrently as above. The best run (the
  session's ranking) becomes the model's evidence (`evidence/vK_polished.json`; `Session.packet`,
  `packets`, `compare`, the status lines and `Outcome.packets` use it, so `finish` and the
  benchmark evaluate the polished reconstruction), and `evidence/vK_polish.json` holds every run,
  the mean, standard deviation (the uncertainty), minimum and maximum of each estimate and the
  evidence before polishing (`Outcome.polished`; `Outcome.summary` adds `params_std` for the
  chosen model). One polish per model; a repeated call returns it.
- **Transfer test** (implemented: `bench/transfer.py`; `nefi scientist-bench --collect
  --transfer --out DIR` for every finished run of a campaign, `nefi scientist-transfer RUN_DIR`
  for one). For instruments with a second recording (a different scan of the same scanner,
  another sequence of the same camera), the accepted instrument model, with its nuisance values
  frozen, is applied to the second recording; the predictive χ there is the discovery metric: a
  model of the instrument transfers, a model of the data does not.

  A `PARAMS` entry may carry `"per_scan": True` for a quantity that legitimately changes between
  recordings (open-beam level, drift coefficients, ambient offset, flash amplitude, a time
  offset). Every other parameter is an instrument parameter and is frozen at its fitted value:
  the transfer file gives it the box `value ± 10⁻⁶ × bracket` (in log space for `log: true`)
  with `init = value` (`transfer.freeze_params`); per-scan parameters keep their bracket and
  start at their fitted value. Constants of the file stay as written (values read off the
  first recording do not follow the second), `WARM_START` is dropped, and a CT file's
  `FanBeamOperator` calls are re-aimed at the second recording's angles
  (`transfer.set_fanbeam_angles`: the `angles_deg=` / `angles=` / positional angle argument of
  every constructor call, aliases followed). Two modes:

  * `reinvert`: the field is inverted again on the second recording through the sandboxed
    runner with the frozen file (the task's budget); reported are `transfer_chi`, the predictive
    χ of the second recording's held-out slices with its own data-derived σ
    (`evaluate.reference_sigma`), and its labels (`transfer_psnr` / `transfer_ssim` against the
    dense-scan reference for CT, `transfer_iou` / `transfer_dice` / defects found against the
    second sequence's mask for PVC), plus the frozen and the refitted values;
  * `predict`: no new fit. The field and every parameter fitted on the task predict views of
    the same scan that the task never used: the file is re-aimed at their angles and its
    forward evaluated in a sandboxed process (`python -m nefi.scientist.bench.transfer
    WORKDIR`: the static allow-list first, the runner's minimal environment, process group,
    CPU-time and file-size limits, wall-clock timeout, restricted builtins and import guard);
    `transfer_chi` uses the task's σ.

  | task | mode | second recording (`transfer.SECOND_RECORDINGS`, built by `tasks.py`) |
  |---|---|---|
  | `real_walnut_ct` | reinvert | the dataset's separate 1200-projection scan of the same slice (`sinogram1200`, in the angular frame of `sinogram120`): views 5, 15, …, 1195 (scanner angles 1.5 + 3k°, half a task step from every task view), binned like the task, the task's hold-out; reference: its FBP1200 (`tasks.walnut_second_recording`) |
  | `real_lotus_ct` | predict | the 240 projections of the 360-projection scan that the task never uses (views 3k + 1 and 3k + 2), binned like the task (`tasks.lotus_unused_views`) |
  | `real_pvc_thermography` | reinvert | PVC-Infrared sequence Z_014: the same camera, flash and plate type, 18 other holes; the task's window, binning and frame times (`tasks.pvc_second_recording`) |

  The fixed conditions are re-applied by their own rules: the literal model, the reference and
  App. H are the files the task generator writes for the second recording (the walnut
  reference reads the open-beam level of every projection off that scan's outer bins), with
  the reference's and App. H's instrument parameters frozen at their fitted values (PVC
  per-scan: `gain`, `flash_delay_s`, `offset` of the reference, `gain`, `offset` of App. H;
  walnut reference: none); the direct published methods run again on the second recording, and
  in `predict` mode their reconstruction is projected at the new angles by the nominal
  projector. `collect(out, transfer=True)` (`campaign.run_transfers`) writes
  `<run>/transfer/transfer.json` next to each `result.json` (redone when the result is newer),
  caches the second recordings in `OUT/_hidden/<task>/transfer_seed<k>/`, adds the columns
  `transfer_mode`, `transfer_chi`, `transfer_rmse`, `transfer_chi_fit`, `transfer_psnr`,
  `transfer_ssim`, `transfer_iou`, `transfer_dice`, `transfer_defects_detected`,
  `transfer_defects_total`, `transfer_per_scan` and `transfer_error` to `results.csv` and a
  "Transfer to a second recording" table to `report.md` (`campaign.transfer_table`).
  `bench/facts.py` (`python -m nefi.scientist.bench.facts --out DIR`) checks candidate
  instrument facts on the raw recordings: the walnut scanner's open-beam drift and steps in both
  scans, the first frames after the flash in all PVC sequences and whether a scatter kernel
  improves the lotus prediction of the unused projections.

### v2.1: fixes from the first real-data campaign

The first campaign on the recorded tasks (§9a) exposed four gaps; v2.1 closes them within the
same contract.

- **Early stops end in the best state** (`nefi/solve/solver.py`, `nefi/solve/batched.py`). A
  warm-started polish run (annealing off, so the patience of the `thorough` budget counts from
  its first step; learning rate × 0.3 after a 50-step warm-up) stopped with `early_stop` after
  801 steps at χ_holdout 1.44, worse than the stored state it started from (1.14): the solver
  kept the last state after the EMA copy, and the first full-size steps had shaken the
  converged field. With `early_stop_patience` both solvers now copy every optimized parameter
  (the field's and the operator's trainable ones) at the lowest data loss measured once
  annealed — before that step's update, so it is exactly the state whose loss was recorded —
  and restore it when the stage ends with `early_stop`, after (and instead of) the EMA copy;
  buffers are not part of the copy. Stage info: `best_step`, `best_data_loss`,
  `best_restored`; a restart's final data loss is the restored one. The runner adds
  `run.decisions["early_stop"]` (`runner.best_state_note`, shown in the agent view), and every
  run of a polish has its `stop` (stage stop reasons, "(best state restored)") next to its
  steps, in the summary and the notebook table.
- **Proposals are dry-run** (§5, §7a). An agent lost an experiment to a forward that
  produced non-finite values (an exp that underflowed, then −ln 0) because `propose` only
  checked the source. `Session.propose` now runs the forward of every new file once in the
  sandbox (CPU, `PARAMS` at their initial values, the field constant at the start level of
  its `PRIOR`, ≤ 120 s) and rejects it with the reason: an exception with its traceback, the
  wrong output shape, NaN or infinite values, an output that does not depend on `x`. No
  experiment is used or recorded. Escape hatch: `--no-dry-run` (`session-propose`,
  `session-init`), `SessionConfig.dry_run`, `ScientistConfig.dry_run`. The protocol states
  what is checked.
- **Sharpening is named** (`screening.py`, `prompts.ATLAS`). A `blur` / `blur_last` fit with
  a negative weight read "σ 0.5 px × −2.75 (an added PSF of ≈ 0 px)", which hid that the data
  are sharper than the prediction. It now reads "sharpening (negative blur) by ≈ s px: … an
  unsharp mask — the data are sharper than the prediction" (`sigma_equivalent_px` = −σ·√|α|,
  `sharpening: true`), and the CT atlas has a row for excess sharpness along the detector
  (projector footprint, binning, export processing: an unsharp mask along the detector or
  sub-ray averaging over the bin).
- **The campaign's lessons in the protocol** (`prompts.py`, `agent_protocol.md`,
  `scientist.md`): an inflated σ estimate of structured data (8.7 against 3.7 in the air
  region of a sinogram) — read `noise.by_level` at its lowest level or a flat region and give
  that σ as `NOISE`; the default TV strength was far too strong on the recordings (weakening
  or removing it took χ_holdout from 1.64 to 1.17 on one of them), and a screen that asks for
  sharpening together with a cartoon-like reconstruction is the signature — scan the TV
  strength early; a warm start from a model that stopped at the noise floor keeps its field,
  so start such a revision from an earlier model; a `NOISE` dict changes the balance between
  the data term and the prior, not only the weighting; and, for external agents, a polish can
  take more than ten minutes (run it in the background when the shell tool has a foreground
  limit) and scratch files in a shared directory carry the run's name as a prefix.

### v2.2: a shared noise map, and statistics of the measurement in a model file

Two gaps of the recorded tasks remained after v2.1. A single global σ was the reference of
every χ on tasks whose noise is not known, although structure inflates a stencil estimate and
the noise of most instruments depends on the signal; the v2.1 advice to pass a hand-read σ as
`NOISE` is withdrawn. And a model file could not use what the data say directly about a
quantity that changes from projection to projection, so a source output that drifts and steps
was parametrized by harmonics fitted to one scan, which did not hold on the second scan.

**The shared noise map** (`nefi/scientist/noise.py`, `runner.data_noise`). On a task without
`noise_std` and `noise_model`, `estimate_noise_level_function(y, observed)` estimates σ as a
function of the local signal level from the measurement alone, on all observed entries
(held-out ones included). For every axis of at least 8 samples it takes a difference along that
axis that cancels smooth structure — the 7-point sixth difference `(1, −6, 15, −20, 15, −6,
1)/sqrt(924)` on axes of at least 32 samples, the 5-point fourth difference `(1, −4, 6, −4,
1)/sqrt(70)` on axes of at least 16, the second difference `(1, −2, 1)/sqrt(6)` otherwise — and
the mean of the data over the stencil as the level; the entries are
binned by level into quantile bins (`min(12, n // 256)` for `n` entries per axis); in each bin
σ is the MAD estimate per axis and the bin takes the minimum over the axes, the axis along
which the signal is smoothest; the per-bin values are smoothed by a 3-bin running median and
interpolated linearly in the level (constant beyond the ends). Integer-valued data never go
below 1/sqrt(12). The curve is constant when it is flat within its own uncertainty: with the
standard error `1.17·σ_b/sqrt(n_b)` of a MAD estimate, a chi-square of the bins about their
weighted mean of at most `dof + 3·sqrt(2·dof)`. Data with fewer than 256 entries per axis keep
nefi's global estimate as a constant map. `sigma_map(y)` gives σ per entry from the local level
of the data, so it depends on no model. The estimate is an upper bound where the signal has
structure finer than the sampling.

The map is the reference of every χ on such tasks: `chi_fit`, `chi_holdout`, `chi_slices`, the
residual statistics and the structure score (residuals over the map), the score and the
acceptance, the stored `sigma` (the map's RMS over the fitted entries), the weights of the
screen (`recon.npz` holds the map as `sigma_map`), `predictive_chi` of the benchmark
(`evaluate.reference_sigma`), the direct human baselines and the fixed model files.
`data_sigma` returns the map's RMS with a source that names the estimator. The map judges the
fit and never weights it: where the data have fine structure it is an upper bound, and weights
from it under-fit exactly those regions (on the lotus-root sinogram a map-weighted fit of the
reference model lost 6 dB against the label). `NOISE = "auto"` therefore fits as nefi does
everywhere, by least squares with one noise level and the discrepancy stop: nefi's single
global estimate when the map varies over the entries, the constant of the map otherwise. Any
`NOISE` decides only how the model is fitted, and the packet reports the χ under the fitted
noise as `own_noise`, `sigma_own_noise`, `chi_fit_own_noise`, `chi_holdout_own_noise` (for
`"auto"` on a varying map: the χ under the one level), never used for acceptance, so models
compare on one scale and none can loosen its own test. A model that wants a weighted fit
declares a signal-dependent `NOISE` read off the noise level function. Tasks with known noise give the same evidence as before. The transfer test
estimates the map of the SECOND recording from that recording: a reinverted recording is a task
of its own, and in prediction-only mode `transfer.recording_sigma` estimates it on the
predicted views. `inspect_data` reports `noise.level_function` (levels, sigmas, counts,
constant flag), `noise.global_rms`, the old Laplacian value `noise.laplacian_sigma`, and
`noise.by_level` / `by_level_fits` from the new curve.

**Statistics of the measurement** (`mechanisms.data_stat`, `nefi/scientist/data_context.py`).
`data_stat(stat, per, *, axis=None, edges=None, index=None)` returns one value per slice along
axis `per` of the current recording's measurement: the mean, median, min or max over the other
axes and observed entries, restricted along `axis` to the first and last `edges` indices or to
`index=(lo, hi)` (negative values count from the end). The values are constants on the device
and dtype of the experiment (or of `like=`), cached per recording and argument set. The process
that runs a model file registers the recording before the file is imported: the experiment and
the polish runs (`runner.run_job`), the dry run of a proposal (`runner.dry_run_job`, which
reports a slice without observed entries in the region and any other error), the fixed model
files of the benchmark (the same runner), and the transfer test, whose recording is the second
one (reinverted through the runner, or, in prediction-only mode, the predicted views of each
batch, `predict_sandboxed(recordings=…)`). Outside these it raises. Hold-out rule: a statistic
uses every observed entry, held-out ones included, so a held-out slice gets the value of its
own region; the evidence lists the statistics a model used (`data_stats`) and the share of the
held-out entries inside their regions (`data_stat_holdout_fraction`). Each distinct statistic
counts as one parameter (`n_params`, the 0.02 term of the score), at most four per model. The
static check needs no change (the blocks of `mechanisms` are importable by name), and
`BLOCKS` lists `data_stat`. The screen tests the idea with `border_axis{a}`: every slice
along `a` rescaled by data / prediction over its first and last 5 % along the last other axis
of at least 8 entries (at least two entries each side), with the `data_stat` call that models it in its description. The walnut
reference model reads its per-projection open-beam levels with `data_stat("mean", per=0,
axis=1, edges=4)` instead of constants written by the task generator, so the same file follows
the second scan; the CT rubric records a `data_stat` call as an open-beam level read off the
data.
