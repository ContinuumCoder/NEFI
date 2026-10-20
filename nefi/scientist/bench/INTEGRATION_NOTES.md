# nefi.scientist.bench: integration notes

How the hidden-physics benchmark (design §9) is wired to the core of `nefi.scientist`, where it
deviates from the design document and why, and what is still open.

## Interfaces used

| need | core interface |
|---|---|
| task files | `Task`, `TaskData`, `HoldoutSpec`, `HiddenTruth` (`task.py`); `Task.save` / `Task.load(hidden=)` |
| model files | `model_spec.validate`, `load_module`, `NuisanceForward` |
| experiments | `sandbox.run` (subprocess) → `SandboxResult.packet`; `runner.run_job` (in-process, tests); `runner.PoissonDiscrepancyStop` (noise-floor stop of `NOISE = "poisson"`) |
| file names, `Job` | `nefi.scientist.sandbox` (`JOB_FILE`, `MODEL_FILE`, `EVIDENCE_FILE`, `Job`) |
| evidence | `EvidencePacket` (`chi_holdout`, `structure`, `params`, `accepted`, `recon`, `run`) |
| agent runs | `Scientist(task, backend, ScientistConfig(run_dir=...)).run()` → `Outcome` |
| external runs | `Session.create(task_dir, run_dir, SessionConfig(...), driver="external")`, `Outcome.load(run_dir)` |
| mock agent | `llm.MockBackend(script or None)`; real models through `llm.make_backend(model, effort=...)` |

Hidden-truth fields: `HiddenTruth` has no slot for the literal model, so the benchmark stores

* `hidden.params` — the truth parameters (design: `truth_params`);
* `hidden.rubric` — tolerances, structural checks and the PSNR alignment (`"align"`);
* `hidden.oracle_source` — the oracle model file;
* `hidden.extra["literal_source"]` — the literal model file;
* `hidden.extra["benchmark_task"]` — the benchmark task name (see "Leakage");
* `hidden.extra["generator"]` — simulator fidelity tag, noise level, seed, size, and for briefs
  that hand the agent a nefi operator the `code_examples` (the exact calls the brief states, the
  names they use and the shape they return; the tests run them as written);
* `hidden.arrays["clean"]` — the noise-free measurement (diagnostics).

## Command entry points

`nefi scientist-make-task / scientist-bench / scientist-report` call `commands.py`:

```python
make_task(name: str, out: str, seed: int = 0) -> str          # task directory (hidden files included)
bench(tasks, conditions, models, seeds, shard, out, max_rounds, mock, *,
      size=None, budget=None, prepare=False, collect=False, agent_model=None, config=None) -> str
report(results_dir: str) -> str                                 # markdown
prepare_cmd(tasks=None, seeds=None, out=None, size=None, conditions=None, *,
            max_rounds=None, agent_model=None, budget=None, config=None) -> str   # JSON text
collect_cmd(out: str) -> str                                    # markdown
```

`scientist-bench --prepare` / `--collect` reach `bench(..., prepare=True)` /
`bench(..., collect=True)`; both return the campaign directory. `None` arguments take the defaults
of `configs/scientist_bench.yaml` (source checkout) or `commands.builtin_defaults()`. The CLI
declares `--size` as an integer; `bench()` maps an integer ≤ 16 to `"tiny"`, anything larger to
`"default"`, and also accepts the names.

Library API (`campaign.py`):

```python
run_campaign(tasks, conditions, models, seeds, out, shard=None, max_rounds=6, mock=None,
             size="default", *, budget=None, device="auto", effort=None, write_report=True) -> Path
prepare(tasks, seeds, out, size="default", conditions=("scientist",), *, max_rounds=6,
        budget=None, agent_model=None, experiment_timeout=900.0) -> list[str]
collect(out, *, run_fixed=True, device="auto", force=False) -> str
report(results_dir) -> str
```

`agent_model` of a run is read, in order, from `outcome.json["agent_model"]`,
`outcome.json["config"]["agent_model"]`, the grid model (API runs), the `MANIFEST.json` entry and
`outcome.json["backend"]`.

## Leakage

* `Task.name` is agent-visible (task summary, figure titles, `PROTOCOL.md`), and the benchmark
  names spell out the mechanism (`camera_blur`, `holography_distance`, …). Public tasks therefore
  carry neutral instrument names (`tasks.PUBLIC_NAMES`: `fluorescence_slide`,
  `two_exposure_camera`, `photon_counting_camera`, `nv_relaxometry`, `flash_thermography`,
  `few_view_ct`, `inline_holography`, `resolution_target`).
* `PROTOCOL.md` embeds the run-directory path, so every agent-facing directory uses the public
  name: `OUT/<public>/<condition>[/<model>]/seed<k>/`. The full tasks (with hidden files) live in
  `OUT/_hidden/<task>/seed<k>/`.
* External agents must be confined to their own run directory. `OUT/_hidden/` holds the truth,
  `MANIFEST.json` maps public names to benchmark tasks, and the sibling run directories hold other
  runs' results. The manifest's `instructions` say so; the session layer cannot enforce it.
* Briefs avoid hints at the hidden mechanism (no "stage reading", no "manufacturer's
  specification").
* `misfit_only` sessions keep the withheld evidence out of everything the agent reads (printed
  output, status lines, `notebook.md`, `transcript.jsonl`, `session.json`, `figures/`); it stays
  in `evidence/` (with `evidence/figures_full/`), `experiments/` and `outcome.json`, which
  `PROTOCOL.md` and the manifest tell the agent not to read.

## Deviations from the design table (§9), with the measured reason

Every change keeps the table's hidden mechanism and truth values. The changes make the mechanism
detectable from the evidence and identifiable for a correct model.

| task | change | reason |
|---|---|---|
| `camera_blur` | binary calibration slide (uniform-dye features on a dark substrate); the literal model has a gain ("proportional"); the gain check is optional | blind PSF width and gain are only identifiable with known emission levels: with a TV/sparse prior a narrower PSF fits exactly with a blurrier image (Levin et al. 2009) |
| `camera_saturation` | two exposures (0.5 s, 2 s) through a known lens PSF (σ = 1.5 camera pixels); response `tanh(s·t·B)/s` (linear and calibrated for dim pixels) | with one exposure and a pointwise forward the literal model fits the data exactly, and random hold-out pixels test inpainting, not physics |
| `poisson_counts` | known PSF σ = 1.2 px; both models use `piecewise_constant(tv=3e-2)` | identity forwards give no inverse problem; with the default TV and no noise-floor stop the Poisson fit over-fits (residual lag-1 ≈ −0.2); the runner now also stops Poisson fits at a mean deviance of 1 per fitted entry |
| `nv_background` | one known Larmor frequency (single unknown field: the runner supports one field), spin-to-spin spread 0.01 GHz in the F3 simulator only; known noise std; PSNR after a least-squares scale fit (`align: "scale"`); rubric requires Γ_bg, the gain check is optional; prior `sparse(gated=False)` | the readout gain is exactly degenerate with the density scale; the gated head stalled on one seed in three |
| `thermal_psf` | thin plate (in-plane heat flow) on a `(n, n, 1)` `HeatOperator` grid, 3 × 3 flash spots (w = 1 mm), `substeps=3, inner_iters=20`, noise 0.6 % of max | implicit-Euler time stepping at one step per frame left a 1.9σ model error at the truth; these settings give 0.5σ at the same cost |
| `ct_transmission` | piecewise phantom, μ ≤ 4 /cm, I0 = 1500, noise 1.5 % of I0 (photon level, known); both models `nonnegative(init=1.0)`; oracle starts at I0 = 1500 (read off the unattenuated rays) | nefi's automatic constant-field init picks μ ≈ 1000 /cm for an exponential forward (zero gradients); from I0 = 1000 the fit stalls |
| `holography_distance` | two holograms at stage readings 30 / 60 µm, true distances 42 / 72 µm (common offset 12 µm); noise 0.5 %; oracle starts at the readings | one hologram makes z identifiable only through the prior; with two, the offset converges from 0 to 11.99–12.08 µm on seeds 0–2 |
| `deconv_wrong_width` | the brief states σ = 3.6 px, the truth is 2.4 px (as in the table); binary target, `binary(0, 1, perimeter=1e-2)`, noise 2 %, bars 4–8 px (tiny: 1 %, 3–6 px) | with the stated 1.0 px < truth the literal model fits to χ = 1.01 / 1.10 (undetectable); a stated width wider than the truth leaves χ ≈ 5 |

Other choices:

* Hold-out is `random`, 10 % of the entries, seeded with the task seed.
* Run directory names, rubric thresholds and source details are in `tasks.py`.
* Default per-task constants are module-level dicts (`CAMERA_SATURATION`, `CT_TRANSMISSION`,
  `HOLOGRAPHY`, `DECONV_WRONG_WIDTH`), so sensitivity studies can change them without editing the
  code.
* The reference models omit `BUDGET` (core contract: an omitted budget uses the task, session or
  campaign budget).
* `configs/scientist_bench.yaml` carries `instance: scientist_bench`, which is not a registered
  instance. The shipped-run-config check in `tests/test_cli.py` skips unregistered instances, so the
  grid file can stay in `configs/`.

## Evaluation semantics

* The evaluated model of an outcome is `Outcome.chosen_model_id` (the `finish` model, else the
  best-scoring one). If that model failed, the best-scoring model is evaluated instead.
* `fit_ok`: 0.8 ≤ χ_holdout ≤ 1.25. `accepted` (the core's rule, including residual structure)
  is reported separately.
* `mechanism`: `recovered` when every structural check and every required parameter check passes,
  `partial` when some do, else `missing`. Optional checks (camera gain, NV gain) are reported but
  never change the level.
* Structural checks parse the source with `ast` and never execute it.
* Parameter checks match names (a pattern of three or more characters matches anywhere in the
  name, a shorter one the leading name token) and accept σ in pixels or physical units and FWHM.
  Hard-coded constants count. A fitted parameter that no check claims by name may pass by value.
  The heuristics can still misfire on unusual names; `result.json` lists every check with the
  value it used (`rubric`).
* `psnr_gain` / `oracle_gap` are filled when `results.csv` is built, by joining the literal / oracle
  rows of the same task and seed, so they are correct across shards.
* Cost columns: `agent_seconds` runs from the agent's first session command to the end of the
  session (prepared external sessions are initialized long before an agent starts, so `seconds`,
  counted from `session-init`, overstates their cost); `active_seconds` is the wall-clock time of
  the experiments, `compute_seconds` that of the inversions. `collect` re-evaluates results
  written before these columns existed, and older outcomes recover them from `session.json` and
  `transcript.jsonl`.

## Measured references (default size, seeds 0–2, one GPU)

`run_campaign(None, ["literal", "oracle"], seeds=3)`: mean ± 95 % CI over seeds of PSNR (dB) and
χ_holdout; mechanism counts over the three seeds.

| task | literal PSNR | literal χ_hold | oracle PSNR | oracle χ_hold | oracle estimates (truth) | s / run |
|---|---|---|---|---|---|---|
| camera_blur | 16.2 ± 1.3 | 2.72 | 22.7 ± 2.3 | 1.01 | σ 1.76–1.79 px (1.8), gain 1.30 (1.3), offset 0.050 (0.05) | 4 |
| camera_saturation | 18.1 ± 8.9 | 6.12 | 32.1 ± 2.8 | 1.06 | scale 1.494–1.496 (1.5) | 5–9 |
| poisson_counts | 26.7 ± 4.4 | 1.54 | 27.7 ± 3.2 | 1.05 | `NOISE = "poisson"` | 6 |
| nv_background | 22.3 ± 2.4 | 10.3 | 58.5 ± 1.1 | 1.01 | Γ_bg 0.1495–0.1499 (0.15) | 3–6 |
| thermal_psf | 5.4 ± 1.6 | 28.4 | 21.7 ± 2.8 | 1.12 | σ 1.244–1.249 px (1.2), emissivity 0.850 (0.85) | 105–110 |
| ct_transmission | −45 ± 8 | 34.4 | 30.7 ± 3.7 | 1.21 | I0 1510–1517 (1500) | 6 |
| holography_distance | 29.3 ± 5.9 | 2.19 | 36.5 ± 12 | 1.12 | offset 11.99–12.08 µm (12) | 5–8 |
| deconv_wrong_width | 16.5 ± 2.4 | 3.26 | 21.8 ± 2.7 | 1.04 | σ 2.41–2.44 px (2.4) | 5–7 |

Mechanism: oracle recovered 24 / 24, literal missing 24 / 24. fit_ok: oracle 23 / 24 (CT seed 2,
χ_hold 1.34), literal 0 / 24. The NV PSNR is after the scale fit; the CT literal PSNR is negative
because the literal model reconstructs μ ≈ 10³ /cm.

## Open points

* `poisson_counts` separates the models mainly through the evidence: the literal model's
  χ_holdout is 1.44–1.64 (not fit_ok) and the residual magnitude grows with the signal
  (`variance_trend` ≈ 0.5). The PSNR gain of the oracle is small (0.5–1.9 dB). With the Poisson
  discrepancy stop (default size, seeds 0–2, CPU) the oracle reaches χ_holdout 1.01–1.09 and
  26.6–29.3 dB; seeds 0 and 2 stop at the noise floor after 751 of 1500 steps (the end of the
  annealing), seed 1 runs the full budget.
* `ct_transmission`: depending on the noise realization, the oracle's χ_holdout lands at
  1.09–1.34 (seed 2 is just outside fit_ok). An agent that starts I0 far from the data maximum
  stalls, which is a fair part of the task but makes outcomes sensitive to the start.
* `thermal_psf` is the slow task (about 110 s per inversion at the default budget on a shared
  GPU); the other tasks take 3–9 s.
* `deconv_wrong_width` and `camera_blur` use nefi's level-set (`binary`) head, whose optimization
  depends on the target. The defaults were checked on seeds 0–2.
* `camera_saturation`: the lens width of the brief is in camera pixels and the generator agrees
  (it blurs the 2× grid with 3 fine pixels; an independent recomputation reproduces the clean
  data to 3·10⁻⁸, and the camera-grid oracle fed the ground truth fits them best at exactly
  1.5 px, residual 0.07σ at the default size). A free width is nevertheless degenerate with the
  sharpness of the field under the oracle prior: with σ free in [0.8, 2.6] the fit settles at
  1.20–1.36 px with a slightly better score (0.073 against 0.102 for the stated 1.5 px; default
  size, seed 0), which is what agents bracketing the "measured" width reported. The rubric
  checks only the saturation, and the guidance now says to keep a measured width unless the
  evidence rejects it beyond the noise of χ_holdout.
* External-agent isolation (see "Leakage") is procedural, not enforced.

## Real-instrument tasks

Recordings of real instruments, read from `$NEFI_DATA` (`tasks.data_root`, `data_available`;
nothing is downloaded). Shared conventions:

* registered with `register_task` but listed in `REAL_TASK_NAMES`, not `TASK_NAMES`: the
  default grid, `commands.builtin_defaults()` and the parametrized tests stay synthetic;
  `scientist-bench --tasks real_...` runs them;
* hidden part: `mechanism = "real instrument; not planted"`, `params = {}`, `gt` only when the
  dataset has a field-shaped reference (else `None`), dataset labels in `hidden.arrays`,
  `rubric = {"real": True, "metrics": <key>, "structure": [...], "params": []}`, the hand-built
  reference model as `oracle_source` and `hidden.extra["reference_source"]` (formerly
  `"expert_source"`, still written; `TaskBundle.hidden_extra`), so the `oracle` condition runs
  the reference, which the reports label `reference`;
* public part: `meta["real_data"] = True` (the task prompt then states the goal: beat the
  published methods on the predictive hold-out and on the dataset labels, no mechanism named),
  no declared noise model (`TaskData.noise_model = None`: the briefs say nothing about noise),
  and a hold-out of **whole slices** — every 6th projection of a CT scan
  (`REAL_CT_HOLDOUT = {"kind": "slices", "axis": 0, "every": 6}`: views 3, 9, …, 117, 20 of
  120) and frames 2, 6 and 10 of the thermography movie (`every: 4`: 2 s, 8 s and 27 s,
  3 of 12), so `chi_holdout` / `predictive_chi` measure the prediction of unseen projections or
  frames; agent conditions get 12 experiments (`campaign.REAL_MAX_ROUNDS`);
* the structural checks only record mechanisms (`mechanisms_present`); added check kinds
  `string` (a string literal other than a docstring), `keyword` (a call keyword) and
  `bc_lateral` (the in-plane kinds of a `bc=` argument);
* `evaluate` scores a real task with `REAL_METRICS[rubric["metrics"]]`
  (`register_real_metric`), also for `rounds_detail` and the literal / oracle PSNR, and sets
  `mechanism = "real"`; `campaign.results_tables` reports real rows in their own tables (every
  condition with `oracle` shown as `reference`, then the `human_baselines` table) and keeps
  them out of the hidden-physics tables and the PSNR figure;
* the published human methods are fixed conditions (`bench/human.py`; see "Human baselines and
  the predictive hold-out" below).

### real_pvc_thermography

Public name `flash_thermography_plate`; PVC-Infrared (Wei, Osman, Valeske, Maldague, Applied
Sciences 13(5):2901, 2023, CC BY 4.0), `$NEFI_DATA/pvc/irtpvc/Z_xxx.mat` + `Z_xxx_mask.png`.
Settings in `tasks.REAL_PVC`; `pvc_bundle(sequence, seed, size, overrides=...)` builds another
recording, `pvc_task_from_frames` builds from arrays (the tests use a synthetic recording).

**The recordings.** All 19 sequences share one setup: the flash between frames 10 and 11, ten
pre-flash frames at ≈ 7850 counts, temporal noise 4.0–4.4 counts per camera pixel and frame, the
plate from row 30 down to the holder (row ≈ 216) and from column 84 to 253. The defect-free
cooling follows the semi-infinite law `(t + 0.07 s)^-1/2` up to ≈ 20 s (the first post-flash
frame sits ≈ 0.17 s after an instantaneous flash), then flattens at the back wall (≈ 150 counts
above ambient at 60 s, 136 at 180 s: a small face loss). The first frame shows a smooth flash
that is ±8 % uneven across the window (a plane removes 75 % of its spatial std, a quadratic
95 %), and the cold image a ±25-count camera pattern (std 22.6 counts; a quadratic leaves 11).

**Sequence and window.** Z_005: ten holes, 2–15 mm across, inside one 160-pixel window (rows
36–195, columns 88–247, 86 mm), 9 % of the data pixels; their contrast on the data grid is
30–370 counts and peaks between 3 s (shallow) and 21 s (deep); no dropped frames (Z_013 has two
near frame 1080). Z_003, Z_004 and Z_014 have more but smaller holes (3–5 % of the data pixels at
2.69 mm per data pixel), Z_002 / Z_011 / Z_020 have two to five. Preparation: 5 × 5 binning
(binned noise ≈ 1.5 counts; the runner's Laplacian estimate is σ ≈ 3.1), the flash found as the
largest rise of the window mean, frames 0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 27, 36 s after the first
post-flash frame, raw counts. Leaving the counts raw is deliberate: the offset and its camera
pattern are part of what an agent has to find; the cold image is not in the data.

**Discretization.** A 1-D column of the solver fitted to the defect-free cooling curve
(amplitude, layer width, diffusivity and Robin coefficient free; 13 frames to 48 s): rms misfit
7.0 % with 8 depth cells (fitted α 0.61 mm²/s), 2.4 % with 12 (0.38), 6.5 / 3.7 / 2.0 % with 16
cells and 1 / 2 / 4 implicit sub-steps per second (≈ 0.26–0.29 mm²/s), 1.8 % with 24 cells
(0.18) and 0.9 % with 32 cells at 0.125 s (0.156 mm²/s, a negligible back-face loss: the
converged answer). Coarse grids pay for their error with a larger α and a larger loss
coefficient. Chebyshev iterations per sub-step: 4 / 5 / 6 / 8 give 2.15 / 2.11 / 2.07 / 2.04 %
(Jacobi 30: 2.04 %). The task uses 16 cells (0.31 mm), 4 sub-steps per second and 6 Chebyshev
iterations; the largest misfit, +6 %, is the 1-s frame. With 4 iterations the 12-parameter
expert stalled with a flat field on one seed in two (χ_holdout 10.7); 6 iterations bound the
per-solve error by ≈ 0.6 %. Because the 16-cell grid fits a bulk diffusivity ≈ 2.2 × the
handbook value, the reference priors bracket α by 0.02–3 × the stated bulk (the 2 × of
`pvc_overrides` would clip it). (These numbers describe the brief's first solver example, which
is unchanged.)

**Solver options and the reference's discretization.** The brief's second example hands the
agent every option of the heat solver for recorded data, with call conventions and units and
nothing about which the recording needs: graded depth cells (`depth_grading`, `depth_cells`,
`depth_spacing`), one sub-step count per 1-s step (`substeps` tuple), the depth-line solver
(`solver="line"`), a flash of finite length timed relative to the first frame (`FlashPulse`,
call argument `time_offset=`), Robin coefficients of both faces as call arguments (`robin_h=`,
`front_h=`, tensors allowed), an in-plane `amplitude=` map and the front-face read-out
(`readout="surface"`). Against the exact cooling of an adiabatic plate at the task's scales
(0.171 mm²/s, an instantaneous flash 0.169 s before the first frame;
`docs/instances/thermal_tomography.md`, "Solver options for recorded data"), the first example's
solver misses frame 0 by 22 % (a 0.21 mm layer read as the average of a 0.31 mm cell) and the 12
frames by 6.7 % rms; 16 graded cells (0.1 mm at the face) with steps of 3 % of the layer's age
(181 implicit steps, `tasks._pvc_schedule`) and the read-out leave 0.69 % rms: frame 0 exact and
a near-uniform +0.7 % on the later frames, the first-order time error of implicit Euler (refining
only the first second does not remove it; 507 steps leave 0.4 %). Fitted to the defect-free
cooling curve as a 1-D column (energy, diffusivity, flash delay and both face coefficients free,
the 12 task frames): rms misfit 0.63 % (0.175 mm²/s, delay 0.163 s, back / front coefficients
5.4e-3 / 5.6e-4 mm/s) against 0.65 % for 128 uniform cells and ≈ 1000 steps (0.171 mm²/s,
0.169 s, 5.3e-3 / 7.6e-4 mm/s: the converged answer); the first example's solver needs
0.43 mm²/s and 0.12 mm/s for 1.53 %. Over 36 s the diffusivity and the back-face coefficient are
nearly degenerate (a second branch at 0.26–0.29 mm²/s and 0.09 mm/s fits the window to 0.45 %);
the late plateau of the recording (150 → 136 counts from 60 to 180 s) puts the total face
coefficient at ≈ 0.004 mm/s, hence the reference's bracket of 0.0005–0.05 mm/s. 20 or 24
graded cells gain < 0.1 % for 14 / 19 % more time per step, so the reference uses 16 (batched
LU inverses of the depth blocks leave CUDA's fast small-matrix path above 16 × 16, ≈ 40 ×
slower; the line solver builds larger blocks' inverses with the Thomas recursion instead).

**Cost.** The default budget of a 32 × 32 × 16 field is 2120 steps; one step costs about the
same as a `thermal_psf` step (1060 steps), so an experiment takes ≈ 2 × `thermal_psf`: back to
back on one shared GPU, 213 s (205 s inversion, 97 ms per step) between two `thermal_psf`
oracle runs of 106 s and 129 s (93 and 114 ms per step).
On a fully loaded GPU the expert took 291–302 s. The window was shortened from 48 to 36 s and the
inner iterations from 8 to 6 for this (with 48 s and 8 iterations: 418–433 s on the loaded
GPU). The graded reference launches about half the kernels per forward + adjoint (8 938 against
16 526: 181 implicit steps × 2 depth-line iterations against 144 × 6 Chebyshev iterations) and
costs 14 % more per optimization step (the time-dependent flash, read-out and back-face
coefficient): 696 against 612 ms per step, measured back to back alone on a GPU that other
projects' training jobs kept at 100 % (2120 steps: ≈ 25 against 22 min there; at the 97 ms per
step of the 213-s measurement above, ≈ 240 s).

**Reference models** (default size, seeds 0–2, deterministic per seed; the whole-frame
hold-out, frames 2, 6 and 10). The reference (the `oracle` condition,
`hidden.extra["reference_source"]`) runs on the brief's second solver: graded depth cells
(0.1 mm at the face), sub-steps growing with the layer's age (181), two depth-line iterations,
the front-face read-out, a `FlashPulse` with a fitted delay (`time_offset=`), the quadratic lamp
profile entering the initial temperature (`amplitude=`), a fitted back-face coefficient
(`robin_h=`, bracket 0.0005–0.05 mm/s) and the quadratic offset surface — twelve parameters
(the two cross terms of the previous reference are dropped). The previous reference (the same
surfaces, a fixed 0.21 mm layer and back-face coefficient, the first example's solver) stays in
the task as `hidden.extra["uniform_reference_source"]`.

| model | IoU 2-D | Dice 2-D | holes found | precision / recall | χ_fit | χ_holdout |
|---|---|---|---|---|---|---|
| previous reference | 0.372 / 0.429 / 0.340 | 0.542 / 0.601 / 0.508 | 9 / 8 / 8 | 0.36–0.47 / 0.84–0.88 | 3.29 / 3.22 / 4.01 | 3.20 / 3.21 / 3.99 |
| reference | 0.277 / 0.276 / 0.269 | 0.433 / 0.433 / 0.424 | 8 / 7 / 8 | 0.35–0.36 / 0.53–0.55 | 2.92 / 2.92 / 2.94 | 1.37 / 1.33 / 1.45 |

The literal model (no conversion to counts) cannot leave a flat field (IoU 0, χ_holdout ≈ 2700
with the earlier random hold-out). The reference predicts the held-out frames 2.5 × better and
recovers the stated bulk diffusivity (0.176 unitless against 0.173 stated; the previous reference
fits 0.33, with 0.46 in its front cells); its fitted delay, 0.164–0.168 s, matches the
recording's `(t + 0.17 s)^-1/2` cooling, and its back-face coefficient settles at
0.0007–0.0009 mm/s (the field takes over part of the late cooling). Its App. H.3 footprint is
weaker (IoU 0.27 against 0.34–0.43). Most of the difference is the 15-mm hole, which is very
shallow: its centre stays warm from 1 s on like a ≈ 0.3 mm ligament (1228 → 1028 counts above the
last frame by 4 s, against 821 → 342 on sound plate), at the resolution of the unknown's 0.31-mm
depth cells. The reference reconstructs it as a low-diffusivity ring around a conductive core,
whose depth-averaged deficit the 2σ̂ rule misses (recall 0.53–0.55 against 0.84–0.88), while the
previous reference absorbs its larger model error in a uniform low block there. Ablations on
seed 0 (same hold-out): the previous solver with the reference's flash, delay, back-face
coefficient and amplitude map: χ_holdout 3.47, IoU 0.378 (these options are neutral on the old
solver; the accurate solver moves both numbers); the graded solver with the previous parameters
(delay 0.17 s and back-face coefficient fixed): 1.59, IoU 0.269; the reference with the front-cell
read-out: 1.43, IoU 0.305 (6 holes); total variation × 3 / × 10: 1.73 / 2.17, IoU 0.314 /
0.315. Going back to the previous reference is one line of `pvc_task_from_frames`
(`oracle_source=uniform_reference`).

The previous reference's estimates agree with the recording: flash tilts −4.7 % / +7.8 % across
the window, offset 7782 counts with a +27…+37-count bowl, gain 3581 counts per unit of the
flash's initial profile. Its ablations (seed 0, with the earlier random 10 % hold-out, which gave
it χ_holdout 3.35–3.69 and IoU 0.35–0.40 over seeds 0–2): NeFTY App. H as published (uniform
flash, scalar offset) IoU 0.16, 3 / 10
holes, χ_holdout 12.6; the expert with its surfaces started at zero instead of at the cold image
and the first frame: with 4 inner iterations one stall (IoU 0.22, χ_holdout 10.7) and IoU 0.21
on seeds 0 / 1, with 8 iterations IoU 0.37 (seed 0); the loss coefficient of the 1-D fit
(0.05 mm/s) instead of the physical 0.005 mm/s (≈ 7 W/m²K): IoU 0.31 / 0.37, χ_holdout
3.75 / 3.36 on seeds 0 / 1 (the physical value is kept); without the back-face loss χ_holdout
4.67 (χ_fit 3.13: the field over-fits in its place; IoU 0.34, 9 / 10); with periodic instead
of zero-flux in-plane boundaries χ_holdout 4.73 (IoU 0.33, 8 / 10). The rubric counts a
back-face loss only from `bc=` (a `"robin"` entry) or a loss parameter, not from a `robin_h=`
keyword alone.

**Open points.**

* χ stays above the noise floor for every model (reference χ_holdout 1.33–1.45, residual
  structure ≈ 0.88; previously 3.2–4.0 on the first example's solver, whose early transient on
  0.31-mm cells was off by ≈ 2–4 % at 1–2 s): frame 0 (χ 4.7–8: the lamp and camera patterns
  beyond quadratic surfaces, and the remaining +0.7 % first-order time error of every later
  frame, which a fitted delay trades against frame 0's 2600-count signal), the shallow 15-mm
  hole (±50–100 counts) and the camera pattern beyond a quadratic surface (≈ 11 counts).
  `fit_ok` is never reached; agents compare χ, structure and the figures.
* Better fits do not raise the App. H.3 footprint: the reference halves χ_holdout and loses
  0.1 IoU, and the agents' models of the pilot showed the same pattern (better χ, fewer holes).
  The score therefore reads the predictive χ and the labels side by side.
* A second-order time integrator (Crank–Nicolson or BDF2 with a matching adjoint) would remove
  the near-uniform +0.7 % offset of the frames after frame 0 at 181 steps (507 implicit steps
  still leave 0.4 %).
* The Robin coefficients are call arguments now (`robin_h=`, `front_h=`, tensors), so a loss can
  be fitted; over the 36-s window it is nearly degenerate with the deep diffusivity (the 1-D
  fits have a second branch at 0.26–0.29 mm²/s and 0.09 mm/s), so a model needs a physical
  bracket for it.
* The evidence figures show a 3-D reconstruction as its middle slice along the first axis (an
  x-depth cross-section); an in-plane view (depth average or depth slices) would help on
  volumetric unknowns.
* The App. H.3 2σ̂ rule over-segments on this grid (predicted 17–23 % of the pixels against 9 %):
  recall is high, precision 0.36–0.45. The rule is kept as published.
* The PVC-Depth labels are not available here; `depth_median_mm` is descriptive only.
* The brief documents the solver's `bc` options including `"robin"`, so that a back-face loss and
  zero-flux in-plane boundaries can be expressed at all; it states nothing about the instrument
  using them.

### real_walnut_ct / real_lotus_ct

Public names `microct_walnut` / `microct_lotus`; FIPS walnut (Hämäläinen et al. 2015,
arXiv:1502.04064) and lotus root (Bubba et al. 2016, arXiv:1609.07299), CC BY 4.0, under
`$NEFI_DATA/fips/walnut` (`FullSizeSinograms.mat`, `GroundTruthReconstruction.mat`) and
`$NEFI_DATA/fips/lotus` (`sinogram.mat`). Settings in `tasks.REAL_CT`; `load_walnut` /
`load_lotus` read the files, `walnut_task_from_arrays` / `lotus_task_from_arrays` build a task
from arrays (the tests use small synthetic fan-beam scans), `lotus_reference` builds the lotus
reference, `evaluate.ct_support_metrics` scores (`rubric["metrics"] = "ct_support"`).

**Projector** (`nefi/physics/fanbeam.py`, `FanBeamOperator`): ray-driven; every ray is sampled
each half pixel along the chord of the grid's circumscribed circle with bilinear `grid_sample`,
all views in one call (chunked above 2^24 points), adjoint by autograd; differentiable in μ and
in `det_shift`, `angle_offset`, `det_tilt` (call keywords, or trainable parameters shared by
`at_resolution`); `rays_per_bin` sub-rays per element; `fbp` (Kak & Slaney §3.4.2, full scans).
Against the walnut dataset's sparse system matrices (`Data82.mat`, `Data164.mat`):

| check | N = 82 | N = 164 |
|---|---|---|
| convention: image = A's column-major reshape, angles −3k°, detector order as `m` | corr 0.99987 (best of 128 flips / rotations / start angles; the best non-equivalent other 0.90) | same convention |
| ellipse phantom: corr, LS scale A / ours, relative RMS difference | 0.99987, 1.0005, 1.3 % | 0.99996, 1.0000, 0.6 % |
| smoothed phantom | | 0.999995, 1.0000, 0.2 % |
| best detector shift between A and ours | 0.000 bins (grid 0.025) | 0.000 bins (grid 0.01) |
| centred disc, largest interior error / peak: ours, A | 0.88 %, 2.1 % | 0.45 %, 1.2 % |

The systematic difference is resolution, not position: bilinear sampling smooths along the
detector (amplitude ratio ours / A 0.99, 0.97, 0.86, 0.75, 0.62 at 10, 30, 50, 70, 90 % of
Nyquist); A is a line model with about 2N non-zeros per row. There is no half-pixel shift. Cost at
N = 164 with 120 views on one GPU: 2.3 ms per forward + backward with a fixed geometry (cached
sampling grid), 5.3 ms with a `det_shift` tensor.

**Walnut data.** The dataset's `m` is exactly `log(max(b) / b)` of the 14-pixel bin means `b`
of `sinogram120` (residual std 2e-15): the maximum reading as I0, no dark correction. The
open-beam level of the projections (outer 4 bins at both ends) drifts from 2176 to 2224 counts
over the scan (2.2 %, 16 times the per-bin noise of 3.1 counts); the two detector ends differ by
2.5 counts. FBP1200 is in the projector's orientation (corr of A·FBP1200 with `m` 0.9964; the
other seven flips ≤ 0.92); its air level is 7329 units and its scale 2.05e-6 /mm per unit.
Projected through the nominal geometry it matches `m` best with a detector shift of +0.25 to
+0.3 mm (corr 0.99638 → 0.99790): the scan's centre of rotation, which the expert fits at
0.263–0.272 mm in every run.

**Lotus data.** The record's `sinogram` is already log-transformed (air about 0.05; projections
360–365 repeat 0–5). The geometry was checked with the consistency of all 360 projections (CGLS
residual on a 176² grid): rotation sense −1 (residual 0.0227 against 0.0543 for +1 on a coarse
grid), detector shift +0.3 mm, pixel pitch 48.6–50.2 µm (residual 0.01170–0.01174, against 0.0123
at 53.6 µm). The "12 cm" detector width of the record's FBP script (53.6 µm for 2240 pixels) does
not fit; 50 µm, the panel's pixel pitch, is used. The record's own matrices
(`LotusData128/256.mat`) use a transposed image, a 429-bin detector padded beyond the panel
(6.36 raw pixels per bin) and `m ≈ (FDD / FOD)(sinogram − 0.05)`, so they are not used. The
reference (`lotus_reference`): Hann FBP, then 200 Adam steps of TV-regularized non-negative
least squares (TV weight 2e-6) on a 256² grid from 360 projections in 4-pixel bins at the
0.3 mm shift; it agrees with the FBP to corr 0.997 and predicts the 120-projection task data to
2.7 % relative RMS (the FBP 3.7 %).

**References** (default budget, seeds 0–2, mean ± 95 % CI;
`run_campaign(["real_walnut_ct", "real_lotus_ct"], ["literal", "oracle"], seeds=3)` on a GPU
shared with other jobs):

| task | model | PSNR (dB) | SSIM | χ_holdout | s / inversion | fitted |
|---|---|---|---|---|---|---|
| walnut | literal | 6.51 ± 0.01 | 0.060 ± 0.008 | 8.37 ± 0.58 | 82 ± 7 | inverted contrast, μ up to 400 /mm |
| walnut | expert | 24.9 ± 0.3 | 0.906 ± 0.003 | 1.18 ± 0.10 | 104 ± 40 | shift 0.263–0.265 mm, dark 16–24 counts, flat-field slope 0.0019, BH −0.04 to −0.06, blur 0.22 bins |
| lotus | literal | 27.9 ± 0.5 | 0.814 ± 0.006 | 6.10 ± 0.08 | 62 ± 9 | |
| lotus | expert | 31.5 ± 0.8 | 0.934 ± 0.008 | 3.57 ± 0.23 | 60 ± 15 | shift 0.308–0.309 mm, air offset 0.019–0.022, BH −0.046 to −0.053 |

χ uses the runner's σ estimate (Laplacian stencils: 8.74 counts for the walnut readings, 0.0105
for the lotus data), 2.8 and 3.6 times the scatter of the open-beam bins, because the sinograms
have structure at the stencil scale (`noise.by_level` of `inspect` rises with the signal for the
same reason). A χ near 1 is not the noise floor on these tasks.

**Expert search** (seed 0, one change at a time). Walnut: the prior strength dominates (TV
0.03 / 0.01 / 0.003 / 0.001 / 0.0003: χ_hold 2.46 / 1.74 / 1.37 / 1.26 / 1.17, PSNR 20.7 / 23.1 /
24.5 / 24.7 / 24.6 dB); a flat-field slope and a detector blur add 0.1–0.3 dB; a grid
representation loses 2 dB; 4 rays per bin gain 0.05 dB at three times the cost. An angle offset
is a gauge (a full uniform scan cannot tell it from a rotated object): fitted at 0.37° it cost
0.9 dB against the reference, so the briefs do not offer it. Lotus: TV 0.001 instead of 0.01
gains 3.3 dB (χ_hold 4.66 → 3.61); the variations around the expert move χ_hold by at most 6 %:
an air slope across the detector (3.55), per-projection air levels (3.55), a detector blur
(3.52), a detector tilt (3.57, fitted −0.021 rad), 4 rays per bin (3.58), scatter,
−log(e^−L' + s) (3.40, s = 0.009), FOD 520 / 560 mm or a 49 µm pitch (3.62 / 3.41 / 3.55; these
rescale the image, 20–24 dB). Without beam hardening the PSNR is higher (32.9 dB, χ_hold 4.10);
a cubic beam-hardening term plus a blur fits much better (χ_hold 2.52) but moves the image away
from the linear reference (24.1 dB, gain 0.75).

Open points:

* Both references are linear reconstructions (FBP1200; the lotus TV reconstruction) and keep the
  scanners' beam hardening, so a model that corrects it more strongly can fit the data better
  and score lower (lotus, cubic beam hardening). PSNR measures agreement with a dense linear
  scan, not with the true attenuation.
* The lotus expert's χ_holdout stays near 3.5: the residual is smooth and flips sign between the
  two halves of the turn inside the object's shadow, and none of offset, beam hardening,
  scatter, tilt, pitch, FOD, strip integration or per-projection air levels removes it (a sample
  or source movement during the scan, or the record's own log transform, are candidates).
* Inversion times are measured on a GPU shared with other jobs (two RTX PRO 6000 at 96–100 %
  load): 40–120 s per inversion at the default budget.
* The rubric's checks are heuristics on the source: a Gaussian kernel built with `exp` also
  counts as a transmission law, and a parameter named `cor_offset` as a centre of rotation and
  an offset.
* The lotus reference costs about 20 s on a GPU at each task generation (cached per process)
  and several minutes on a CPU.

## Human baselines and the predictive hold-out (round 2)

Round 1 compared the agents with one hand-built model per instrument, tuned over about thirty
variants against the recording (formerly `expert`, now the condition label `reference`; the
campaign still runs it as `oracle`, from `oracle_source`). Round 2 adds the methods
practitioners publish for such data as fixed conditions (`bench/human.py`), run as published on
the fitted entries only (the hold-out never enters) and never tuned against the labels, and
makes the hold-out predictive: whole projections (CT, every 6th: 20 of 120) or frames
(thermography: 2, 8 and 27 s, 3 of 12) never enter any fit, and `predictive_chi` scores the
prediction of those slices with the same data-derived σ for every condition (the runner's
estimate; no real task declares a noise model).

| condition | method | published in |
|---|---|---|
| `literal` | the brief taken literally (model file inverted by nefi) | — |
| `fbp` | fan-beam FBP, ramp filter, nominal geometry, of the log-transformed data (walnut: `log(I0 / reading)` with `I0` the largest fitted reading, as the dataset's own `m`; lotus: the exported projections), trapezoidal angular weights for the 100 fitted views | Kak & Slaney 1988, §3.4.2; the datasets' FBP scripts |
| `tikhonov` | `(AᵀA + 10 I) μ = Aᵀm` by conjugate gradients from zero, MATLAB `pcg` defaults (20 iterations, tolerance 1e-6), nominal projector | Tikhonov 1963; FIPS `example.m` (walnut), `Lotus_Tikhonov.m` |
| `tv_nominal` | `min_{μ≥0} ½‖Aμ − m‖² + λ TV(μ)`, nominal projector, no calibration, Chambolle–Pock; λ by hold-out cross-validation inside the fitted projections (every 5th validates; half-decade grid, 200 warm-started iterations per value, 1000 for the final solve) | Rudin, Osher & Fatemi 1992; Sidky & Pan 2008; Chambolle & Pock 2011 |
| `nefty_app_h` | NeFTY App. H as published (`hidden.extra["app_h_source"]`: offset + gain × the front face for a uniform flash, Robin back face, zero-flux in-plane boundaries), inverted by nefi | NeFTY (arXiv:2603.11045) App. A.5, H |
| `ppt` | pulsed phase thermography: DFT phase of the 9 fitted frames on a 1-s grid (linear interpolation), contrast against the median pixel at 0.01–0.5 Hz, depth 1.82·sqrt(α / (π f)), mask at 2 robust σ | Maldague, Galmiche & Ziadi 2002; Ibarra-Castanedo & Maldague 2004 |
| `tsr` | thermographic signal reconstruction: 5th-order log-log polynomial per pixel over the fitted frames from 1 s on, rise above an ambient level fitted with the semi-infinite law up to 15 s, depth 1.8·sqrt(α t_peak), mask at 2 robust σ | Shepard et al. 2002; Shepard & Beemer 2015 |
| `reference` | the hand-built reference model of the task | this benchmark, round 1 |

**Results** (default size, seeds 0–2, mean ± 95 % CI where the seeds differ; the classical
methods are deterministic; `run_campaign(REAL_TASK_NAMES, [literal, fbp, tikhonov, tv_nominal,
nefty_app_h, ppt, tsr, oracle], seeds=3)` from a frozen copy of the tree on GPU 0, shared with
other jobs):

| task | condition | PSNR (dB) | SSIM | IoU 2-D | Dice 2-D | holes | predictive χ | time (s) |
|---|---|---|---|---|---|---|---|---|
| walnut | literal | 6.51 ± 0.00 | 0.062 | | | | 8.84 ± 0.29 | 329 |
| walnut | `fbp` | 21.98 | 0.730 | | | | 7.93 | 0.5 |
| walnut | `tikhonov` | 19.74 | 0.726 | | | | 5.34 | 2.6 |
| walnut | `tv_nominal` | 24.11 | 0.894 | | | | 3.06 | 151 |
| walnut | reference | 24.84 ± 0.22 | 0.908 | | | | 1.17 ± 0.00 | 440 |
| lotus | literal | 27.81 ± 0.40 | 0.813 | | | | 5.85 ± 0.09 | 211 |
| lotus | `fbp` | 29.99 | 0.866 | | | | 7.36 | 0.5 |
| lotus | `tikhonov` | 30.12 | 0.873 | | | | 5.99 | 2.0 |
| lotus | `tv_nominal` | 34.11 | 0.954 | | | | 5.21 | 142 |
| lotus | reference | 31.27 ± 0.65 | 0.931 | | | | 3.32 ± 0.05 | 296 |
| PVC | literal | | | 0 | 0 | 0 / 10 | 2644 | 1124 |
| PVC | `nefty_app_h` | | | 0.159 ± 0.041 | 0.274 ± 0.061 | 3.3 ± 1.4 / 10 | 3.01 ± 0.05 | 1325 |
| PVC | `ppt` | | | 0.511 | 0.676 | 10 / 10 | — | 0.003 |
| PVC | `tsr` | | | 0.112 | 0.201 | 9 / 10 | — | 0.002 |
| PVC | reference (uniform grid) | | | 0.381 ± 0.11 | 0.550 ± 0.12 | 8.3 ± 1.4 / 10 | 3.47 ± 1.1 | 1339 |

The PVC reference of this campaign is the round-1 model on the uniform 16-cell grid (now
`hidden.extra["uniform_reference_source"]`). The graded-solver reference that replaces it as
`oracle_source` (see the PVC section) was measured with the same whole-frame hold-out by the
solver work: predictive χ 1.37 / 1.33 / 1.45, IoU 0.277 / 0.276 / 0.269, Dice 0.433 / 0.433 /
0.424, 8 / 7 / 8 holes on seeds 0–2 — it predicts the held-out frames 2.5 times better and
outlines fewer pixels of the holes.

Findings:

* The predictive hold-out separates the instrument models from the reconstructions with the
  nominal physics. The walnut reference predicts the 20 unseen projections at χ 1.17 (round 1,
  random entries: 1.18), while every published method stays at 3.1–7.9; on the lotus the
  reference reaches 3.32 against 5.2–7.4. The dataset labels barely tell them apart: on the
  walnut TV-regularized least squares comes within 0.7 dB of the reference (24.1 against 24.8
  dB, SSIM 0.894 / 0.908), and on the lotus it beats it by 2.8 dB (34.1 against 31.3) — the lotus
  label is itself a TV-regularized reconstruction (at the calibrated shift, from 360
  projections), so it rewards TV-type images whatever their physics.
* FBP and Tikhonov predict the data poorly (χ 5.3–7.9): neither is data-consistent (FBP's
  reprojection does not reproduce its input; 20 CG iterations at α = 10 stop early). Tikhonov
  as scripted (α = 10, 20 iterations) is the weakest walnut reconstruction (19.7 dB).
* On the thermography plate, PPT on the 9 fitted frames finds all ten holes (IoU 0.51, Dice
  0.68, recall 0.99), more than any fitted diffusivity volume (uniform-grid reference IoU 0.38,
  8–9 holes; graded reference 0.27; App. H 0.16, 3 holes); TSR is weak on 8 unevenly spaced
  frames (IoU 0.11). A method that reads only the phase of the decay locates the holes best;
  the agents have a strong label baseline to beat, and the predictive χ is the axis on which a
  model of the instrument can win.
* The frame hold-out (2, 8 and 27 s) leaves the flash frames in the fit. App. H as published
  misfits the flash frame badly (χ 44.9 on frame 0 against 4.7 for the uniform-grid reference
  and 8.1 for the graded reference, seed 0) yet predicts the held-out frames slightly better
  than the uniform-grid reference (3.01 against 3.47): its error sits where nothing is held out.
  `chi_by_slice` shows it; the predictive χ alone does not.
* The TV weight chosen by cross-validation is interior to the grid on both scans (walnut λ =
  0.039, lotus 0.125, ten times the data-derived scale); FBP and Tikhonov have no free choice.

Cost: one shard per GPU process, 2–3 shards in parallel on a GPU shared with 15–19 other
processes at 100 % load. Per step the inversions ran 4–5 times slower than in round 1 (walnut
133–215 ms, PVC 509–630 ms per step against 35–65 and 97 ms), so the model-file experiments
took 3.5–7 min (CT) and 19–22 min (PVC) here; on a lightly loaded GPU the same budgets take 1–2
min (CT) and 3.5 min (PVC) as measured in round 1. TV-nominal costs 2.5 min under this load (2200
cross-validation and 1000 final iterations), FBP and Tikhonov seconds, PPT and TSR milliseconds.
Peak GPU memory per experiment is 0.1–0.7 GB; three shards building the lotus reference at once
ran out of memory next to the other jobs (the runs were redone sequentially).

Open points:

* `predictive_chi` uses one global σ on the real tasks (the runner's stencil estimate, 2.8–3.6
  times the scatter of the open-beam bins on the CT scans), so it is a normalized RMSE of the
  held-out slices, dominated by the bright entries when the noise grows with the signal, not a
  noise-floor test. A scoring noise model per task (e.g. Poisson–Gaussian from repeated
  open-beam readings) would make it a likelihood χ.
* A signal-dependent `NOISE` makes the χ the agent sees (and its acceptance) depend on its own
  declared numbers; the benchmark ranks by `predictive_chi`, which does not.
* The masked residual of a whole-slice hold-out has empty rows, so the residual spectrum of a
  structured residual leaks about 1/6 of its low-frequency energy to the comb of the hold-out
  period; `structure_score` is slightly optimistic, equally for every model of a task.
* PPT and TSR see only the 9 fitted frames of the task (the recording has 1810 at 10 Hz); on
  the full sequence they would be stronger. TSR drops the flash frame and fits the ambient level
  with the semi-infinite law because the task data hold no pre-flash frame.
* `tikhonov` uses α = 10 in the projector's units (mm). The walnut's dataset matrix has the same
  units, so this is its script; the lotus matrix differs (transposed image, padded detector), so
  α = 10 there is a transfer, not the script's exact strength.
* The thermography rows used the PVC model templates and heat solver of the frozen tree (the
  uniform-grid reference); the PVC brief and reference have since moved to the graded solver
  (numbers above), while `app_h_source` and the literal model are unchanged.
* A frame hold-out that keeps the flash frames in the fit does not test the flash model; a
  second hold-out of the earliest frames (or a per-slice score) would.

## Transfer test (workflow v2, design §13)

`bench/transfer.py` applies a run's accepted model to a second recording of the same instrument
with its instrument parameters frozen; the predictive χ there (`transfer_chi`) is the discovery
metric. `bench/facts.py` checks the candidate instrument facts of the pilot on the raw data.

### Definitions

* **Per-scan parameters.** A `PARAMS` entry may carry `"per_scan": True` for a quantity that
  legitimately changes between recordings (open-beam level, drift coefficients, ambient offset,
  flash amplitude, a time offset). Every other entry is an instrument parameter, frozen at its
  fitted value: the transfer file gets the box `value ± 1e-6 × bracket` (in log space for
  `log: true`; `transfer.FROZEN_WIDTH`) with `init = value`, so the optimizer cannot move it
  (`transfer.freeze_params`). Per-scan entries keep their bracket and start at their fitted
  value. `per_scan=None` takes the file's flags, a list names the per-scan parameters (files
  written before the flag), `"all"` frees every parameter (a refit: the in-sample bound).
* **The transfer file.** The accepted file as written, with `WARM_START` dropped (it names an
  experiment of the first recording; the transfer starts cold), the `FanBeamOperator`
  constructor calls of a CT file re-aimed at the second recording's angles
  (`transfer.set_fanbeam_angles`: `angles_deg=`, `angles=` or the positional angle argument of
  every constructor call, aliases followed; a CT file without one cannot be transferred and
  gets an error result), and the frozen `PARAMS` (the `per_scan` keys removed, so the file
  validates under today's contract). Module constants stay as written: numbers read off the
  first recording (a per-projection table, an ambient level) do not follow the second one —
  that is what the test measures.
* **`reinvert`** (walnut, PVC): the field is inverted again on the second recording through
  the sandboxed runner (`baselines.run_fixed_model`, the task's budget, the run's seed);
  `transfer_chi` is the predictive χ of the second recording's held-out slices (the task's
  hold-out pattern) with that recording's data-derived σ (`evaluate.reference_sigma`), next to
  its labels: CT `transfer_psnr` / `transfer_ssim` (`ct_support` against the dense-scan
  reference), PVC `transfer_iou` / `transfer_dice` / defects found (`pvc_defects` against the
  second sequence's mask).
* **`predict`** (lotus): no new fit. The field and every parameter fitted on the task predict the
  240 projections of the same scan that the task never used; the file is re-aimed at their
  angles (two batches of 120 views, 1° and 2° after the task's views, so files with per-view
  constants keep their shapes) and its forward runs in a separate process
  (`transfer.predict_sandboxed`: `python -m nefi.scientist.bench.transfer WORKDIR`, the static
  allow-list first, `sandbox.sandbox_env`, a process group, CPU-time and file-size limits, a
  wall-clock timeout, `load_module` with restricted builtins). `transfer_chi` uses the task's σ.
* **Fixed conditions** are re-applied by their own rules: the literal model, the reference and
  App. H are the files the task generator writes for the second recording (data-derived
  constants and starting values re-read there: the walnut reference's per-projection open-beam
  levels come from the second scan's outer bins), with the instrument parameters of the
  reference and App. H frozen at the values fitted on the task. Their per-scan sets
  (`SECOND_RECORDINGS[task].per_scan`; the reference files predate the flag): walnut reference
  none; PVC reference `gain` (flash energy × camera gain), `flash_delay_s`, `offset` (the
  camera pattern `offset_*`, the lamp profile `flash_*` and the back-face loss stay frozen);
  App. H `gain`, `offset`. The direct published methods (FBP, Tikhonov, TV, PPT, TSR) run again
  on the second recording as published; in `predict` mode their reconstruction is projected at
  the new angles by the nominal projector (`human.ct_predict_at`). PPT / TSR have labels but no
  χ.

| task | mode | second recording (`transfer.SECOND_RECORDINGS`) |
|---|---|---|
| `real_walnut_ct` | reinvert | `sinogram1200` (the separate 1200-projection scan, `tasks.load_walnut_dense`), views 5, 15, …, 1195 (scanner angles 1.5 + 3k°), 14-pixel bins, the task's hold-out (views 3, 9, …); reference: FBP1200 scaled against this subset; `tasks.walnut_second_recording` (angle offset through `REAL_CT["walnut"]["angle_offset_deg"]`, which the generated sources write as `[-1.5 - 3.0 * k for k in range(120)]`) |
| `real_lotus_ct` | predict | `sinogram` views 3k + 1 and 3k + 2 of the first 360, 16-pixel bins (`tasks.lotus_unused_views`) |
| `real_pvc_thermography` | reinvert | Z_014 (`tasks.pvc_second_recording`, `REAL_SECOND["pvc"]`): 18 holes in the window, 15 on the data grid, 13 % of the data pixels; Z_004 (12 small holes, 4.8 %) and Z_017 (10 holes, 14 %) are the alternatives |

Checked on the data before choosing: after a flat field per projection, view `10k` of
`sinogram1200` matches view `k` of `sinogram120` to a correlation of 0.99916 (offsets ±1 view:
0.99899 / 0.99884; a reversed sequence ≤ 0.90), the mean detector shift between the scans is
0.38 raw pixels (0.019 mm) and the total attenuation per view agrees to 0.07 % ± 0.23 %: the two
scans share the angular frame and the centre of rotation, so the walnut's geometry is frozen.
The PVC sequences share the plate and the flash: the sound-plate rise at 20 s over 1 s is
0.234 ± 0.005 in all 19 sequences and the rise at 1 s 1001 ± 14 counts (Z_005: 992, Z_014:
990), while the ambient level differs (7804–8114 counts).

Layout: `<run>/transfer/` holds `transfer.json` (the result: mode, recording, per-scan,
frozen and refitted values, the transfer scores, σ, seconds, error), `task/` (the second
recording's public files) and `experiment/` (reinvert) or `predict/` and `prediction.npz`
(predict). The second recordings of a campaign are cached in
`OUT/_hidden/<task>/transfer_seed<k>/` (a task directory with its hidden files, or
`views.npz` / `views.json`). `collect(out, transfer=True, transfer_tasks=None)` runs
`campaign.run_transfers` (also callable with `tasks=`, `conditions=`, `seeds=` to split a
campaign over processes) after the evaluation; `load_results` merges `transfer.json` into the
rows, `results.csv` gains `transfer_mode`, `transfer_chi`, `transfer_rmse`, `transfer_chi_fit`,
`transfer_psnr`, `transfer_ssim`, `transfer_iou`, `transfer_dice`,
`transfer_defects_detected`, `transfer_defects_total`, `transfer_per_scan`, `transfer_error`, and
`report.md` the table "Transfer to a second recording" (`campaign.transfer_table`). A transfer
is redone when its run's `result.json` is newer, with another `TRANSFER_VERSION`, or with
`force`. `run_campaign(..., fixed_timeout=)` raises the wall-clock limit of the fixed model-file
runs (default 30 min) for fully loaded GPUs.

### Needed from the model-file contract (`model_spec.py`, not changed here)

* `_parse_params` must accept the key `"per_scan"` (a bool, default `False`; anything else is a
  validation error). Today it rejects unknown keys, so a model file that carries the flag is
  refused by `propose`. The runner ignores the flag; `ParamSpec` may keep it (`per_scan: bool =
  False`, in `to_dict` / `summary`) so the evidence and the notebook can show it. The bench
  reads the flag with `ast` (`transfer.per_scan_names`) and strips it from transfer files, so the
  transfer works with either contract.
* Once accepted, the reference templates (`tasks._PVC_EXPERT`, the App. H template) can carry
  the flags; `SECOND_RECORDINGS[...].per_scan` then only serves files written before.
* The agent protocol and prompts (`prompts.py`, `docs/scientist/agent_protocol.md`) should
  state the contract: mark with `"per_scan": True` what changes between recordings of the
  instrument (open-beam level and drift, ambient offset, flash amplitude and timing) and keep
  numbers read off the data out of module constants when they are per-scan; the benchmark
  applies the accepted model to a second recording with the other parameters frozen.
  Per-projection nuisances cannot be per-scan parameters within the 12-parameter limit (see
  the open points).

### Commands

Wired in `nefi/cli.py` / `nefi/scientist/cli.py` (by the workflow-v2 work):

```
nefi scientist-bench --collect --transfer --out DIR [--tasks a,b]
nefi scientist-transfer RUN_DIR [--task NAME|DIR] [--out DIR] [--per-scan a,b|all] [--device D]
                        [--budget B] [--seed S] [--size S] [--timeout S]
```

They call `commands.bench(..., transfer=True)` (collect, then `campaign.run_transfers`;
`--tasks` restricts it) and `commands.transfer_cmd(run_dir, task=None, out=None, per_scan=None,
device=None, budget=None, seed=None, size=None, timeout=None) -> str` (the JSON of
`transfer.json`). `transfer_cmd` splits the `--per-scan` string itself (`all` frees every
parameter) and finds the run's task: from the campaign the run belongs to (`OUT/_hidden` and
the cached second recording), else from `--task` (a task directory with hidden files, or a
benchmark name generated from `$NEFI_DATA`), else from the public name and seed of the run's
`task/` copy.

### Results: the fixed conditions (seed 0, the task's budget)

`run_campaign(REAL_TASK_NAMES, fixed conditions, seeds=[0])` then `run_transfers` from a
frozen copy of the tree on GPU 0, shared with nine other processes at 100 % load (one
inversion: walnut 5–9 min, lotus 4–6 min, PVC 20–30 min; the lotus task was built on the CPU,
15 min, because the GPU had no memory left for its reference). Task columns: the first
recording, as in round 2 (walnut reference 24.8 dB / χ 1.17, PVC reference χ 1.37 / IoU 0.277).

| task (mode, second recording) | condition | predictive χ (task) | transfer χ | second recording's labels | refitted there |
|---|---|---|---|---|---|
| walnut (reinvert, 1200-projection scan) | literal | 8.65 | 14.2 | 6.50 dB / SSIM 0.066 | — |
| | `fbp` | 7.93 | 20.3 | 21.8 dB / 0.721 | (I0: largest reading) |
| | `tikhonov` | 5.34 | 12.8 | 18.9 dB / 0.692 | (I0: largest reading) |
| | `tv_nominal` | 3.06 | 12.1 | 24.2 dB / 0.871 | λ by cross-validation |
| | reference | 1.17 | **1.21** | 26.3 dB / 0.916 | nothing (I0 per projection re-read) |
| | reference, every parameter refitted | | 1.19 | 26.1 dB / — | all five |
| lotus (predict, 240 unused projections) | literal | 5.76 | 5.62 | | |
| | `fbp` | 7.36 | 6.67 | | |
| | `tikhonov` | 5.99 | 5.09 | | |
| | `tv_nominal` | 5.21 | 4.92 | | |
| | reference | 3.39 | **3.27** | | |
| PVC (reinvert, Z_014, 18 holes) | literal | 2644 | 2689 | IoU 0, 0 of 18 | — |
| | `nefty_app_h` | 2.99 | 2.82 | IoU 0.220 / Dice 0.361, 10 of 18 | gain, offset |
| | `ppt` | — | — | IoU 0.615 / Dice 0.762, 16 of 18 | — |
| | `tsr` | — | — | IoU 0.165 / Dice 0.283, 9 of 18 | — |
| | reference | 1.37 | **1.55** | IoU 0.242 / Dice 0.390, 13 of 18 | gain, flash delay, offset |
| | reference, every parameter refitted | | 1.56 | IoU 0.338 / Dice 0.505, 11 of 18 | all twelve |

* **Walnut.** The reference, with all five scanner parameters frozen at the values fitted on
  the 120-projection scan (detector shift 0.264 mm, dark level 20.5 counts, flat-field slope
  0.0019, beam hardening −0.048, blur 0.22 bins) and the open-beam level of every projection
  read off the second scan, predicts the second scan's held-out projections at χ 1.21; refitting
  all five there gives 1.19 (shift 0.282 mm, dark 34, beam hardening −0.090, blur 0.20): the
  scanner model transfers, and freezing costs 2 %. The published nominal-geometry methods lose
  their prediction (FBP 7.9 → 20.3, Tikhonov 5.3 → 12.8, TV 3.1 → 12.1): one open-beam level
  (the largest reading) cannot follow the second scan's tube output, which drifts by 20 % (2 %
  in the task's scan); their labels barely move (TV 24.1 → 24.2 dB). The literal model stays
  meaningless (6.5 dB). The reference's PSNR is higher on the second recording (26.3 against
  24.8 dB) because the label, FBP1200, is that scan's own reconstruction.
* **Lotus.** Predicting the 240 unused projections ranks the methods as the task's 20 held-out
  ones do, each χ 2–15 % lower (the unused views lie 1° and 2° from task views, most of them
  fitted; a held-out view lies 3° from its fitted neighbours). It tests angular consistency
  within one scan, not a new recording.
* **PVC.** The reference transfers at χ 1.55 (task 1.37) with the camera pattern, the lamp
  profile and the back-face coefficient frozen, and refitting all twelve parameters on Z_014
  predicts its held-out frames no better (1.56), although it fits the fitted frames better
  (χ_fit 3.29 against 3.94) and outlines more of the holes (IoU 0.34 against 0.24): the higher
  χ belongs to Z_014 (18 holes on 13 % of the data pixels, against 10 holes on 9 %), not to the
  freezing. The refit finds the same lamp profile (tilts −0.050 / +0.077 against −0.046 /
  +0.078) and the same per-scan values as the frozen transfer (flash delay 0.138 s and gain 119
  against 0.137 s and 118), but another offset surface (x terms −30 / +53 counts against −12 /
  +36) and a smaller back-face coefficient (0.00052 against 0.00072 mm/s): the offset surface is
  partly specific to the recording. The fitted delay and gain move between the sequences
  (0.165 → 0.137 s, −9 %) although their raw early cooling is the same (apparent delay 0.19 s,
  the rise at 1 s 992 and 990 counts; facts below), so these per-scan values absorb more than
  the flash. App. H (gain and offset only, both per-scan) transfers at 2.82; PPT finds 16 of the
  18 holes of Z_014 (IoU 0.62): the label ranking of round 2 holds on the second sequence.

### Results: candidate instrument facts (`python -m nefi.scientist.bench.facts`)

**Walnut scanner, open-beam level per projection** (mean of the outer 56 detector pixels at
both ends; noise: robust σ of the change between consecutive projections over √2; step: a
change beyond 5 robust σ):

| scan | views | level (counts) | range | first → last | noise | largest step | steps > 5σ |
|---|---|---|---|---|---|---|---|
| `sinogram120` (the task) | 120 | 2195 | −0.88 … +1.31 % | −0.53 % | 0.070 % | +0.33 % (3.3 σ) between projections 35 and 36 (108°) | 0 |
| `sinogram1200` (the second scan) | 1200 | 2010 | −10.2 … +10.0 % | −11.8 % | 0.089 % | −1.11 % (8.8 σ) at 978→979 (293.7°) | 9 |
| its views 5::10 (the transfer recording) | 120 | 2010 | −10.2 … +9.9 % | −12.9 % | 0.23 % | −3.95 % at views 1→2 (7.5°) | 1 |

The tube output drifts in both scans; the 1200-projection scan (ten times longer) rises 4.6 %
to a maximum at 64° and falls 18 % to 310°, with steps beyond 5 σ at 140°, 291°, 294° and
352°. The task scan's "+1.2 % step at projection 35" of the pilot is a 0.33 % change at 3.3 σ
inside a rise, not a step beyond the noise. Tube-output drift is an instrument fact; its shape
is per scan, so it is per-scan in a model (a table of per-projection levels read off one scan
does not transfer).

**PVC-Infrared, the first frames after the flash** (all 19 sequences; sound plate of the task's
window, more than 8 camera pixels from a hole; frame 0 is the first camera frame after the
flash, frame 1 the next, 0.1 s later; the semi-infinite law A (t + d)^-1/2 fitted over
0.1–1 s and over 1–10 s and extrapolated to frame 0):

| | ambient (counts) | rise at 1 s | frame 0 / frame 1 | d (0.1–1 s) | frame 0 / law (0.1–1 s) | d (1–10 s) | frame 0 / law (1–10 s) | rise 20 s / 1 s |
|---|---|---|---|---|---|---|---|---|
| median of 19 | 7830 | 997 | 1.287 | 0.190 s | 1.05 | 0.093 s | 0.75 | 0.235 |
| range of 18 (Z_007 apart) | 7804–8114 | 990–1051 | 1.283–1.290 | 0.187–0.192 s | 1.04–1.05 | 0.055–0.142 s | 0.58–0.92 | 0.224–0.241 |
| Z_007 | 7806 | 1023 | 1.72 | 0.111 s | 1.26 | 0.027 s | 0.63 | 0.229 |

The early transient is the same in 18 of 19 sequences (frame 0 / frame 1 = 1.287 ± 0.002,
apparent flash delay 0.190 ± 0.002 s, frame 0 at 1.05 of the law fitted to the first second):
a property of the camera and the flash, not of the plate; in Z_007 the first frame comes
earlier after the flash (0.11 s), so the flash-to-frame timing is per recording. Against the
law fitted over 1–10 s the first frame sits at 0.58–0.92 (median 0.75): the "0.81 of the 1/√t
extrapolation" of the pilot depends on the fit window, and "1.15" does not reproduce with
either definition. The plate (rise at 20 s over 1 s: 0.234 ± 0.005) and the flash energy (rise
at 1 s within ±1 % in 17 sequences, Z_007 +3 %, Z_015 +5 %) are the same; the ambient level is per
recording.

**Lotus scanner, a scatter kernel** (the reference with and without a wide Gaussian kernel
along the detector, −log((1 − f) e^−A + f K ∗ e^−A) + air offset, both fitted on the task's 120
views, then predicting the 240 unused projections):

| model | χ_fit | predictive χ (20 held-out) | transfer χ (240 unused) | +1° / +2° | PSNR / SSIM | fitted |
|---|---|---|---|---|---|---|
| reference | 3.18 | 3.36 | 3.23 | 3.24 / 3.22 | 31.4 / 0.930 | shift 0.311 mm, air 0.021, BH −0.049 |
| + scatter kernel | 3.20 | 3.35 | 3.24 | 3.25 / 3.23 | 31.2 / 0.932 | f = 0.021, width 15 bins |

The kernel takes 2 % of the signal and changes no χ beyond the run-to-run spread (two runs of
the same reference: 3.23 and 3.27): a scatter halo is not what the lotus data lack.

### Open points

* `model_spec` does not accept `"per_scan"` yet (see above); until it does, agents cannot flag
  per-scan parameters and every parameter of an agent's file is frozen. The campaigns of rounds
  1 and 2 predate the flag: `--per-scan a,b` declares them after the fact (recorded in
  `transfer.json`).
* Per-projection nuisances do not fit the contract: a tube output that drifts by 20 % with
  steps (the walnut's second scan) needs one level per projection, which no model file can read
  off the data and no 12-parameter file can fit. The reference re-reads them by its rule (its
  generator), agents can only fit a parametric drift, so the walnut transfer favours the
  reference. A per-slice per-scan parameter (fitted per projection or frame, outside the
  12-parameter limit) would close the gap.
* The lotus mode tests one scan's angular consistency; the lotus record has no second scan.
* `transfer_chi` inherits `predictive_chi`'s single data-derived σ per recording (a normalized
  RMSE, not a likelihood χ), and runs are not bit-reproducible on a GPU (the lotus reference: 3.23
  and 3.27 in two runs), so differences of a few per cent are ties.
* One second sequence cannot tell the instrument from the plate: on Z_014 the frozen and the
  refitted PVC reference predict alike while their offset surfaces differ, and the per-scan
  delay and gain move although the raw early cooling does not. A transfer to several sequences
  (Z_004, Z_017) would show which of the reference's parameters belong to the camera and which
  to the recording (`REAL_SECOND["pvc"]["sequence"]`, or `recording=` of `transfer_test`).
* The walnut's transfer label (FBP1200) is the second scan's own reconstruction, while the task
  compares against another scan's reconstruction: the PSNR columns of the task and of the
  transfer are not on the same footing.
