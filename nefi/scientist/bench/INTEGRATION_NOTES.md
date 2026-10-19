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
  `rubric = {"real": True, "metrics": <key>, "structure": [...], "params": []}`, the expert model
  as `oracle_source` and `hidden.extra["expert_source"]` (`TaskBundle.hidden_extra`), so the
  `oracle` condition runs the expert;
* the structural checks only record mechanisms (`mechanisms_present`); added check kinds
  `string` (a string literal other than a docstring), `keyword` (a call keyword) and
  `bc_lateral` (the in-plane kinds of a `bc=` argument);
* `evaluate` scores a real task with `REAL_METRICS[rubric["metrics"]]`
  (`register_real_metric`), also for `rounds_detail` and the literal / oracle PSNR, and sets
  `mechanism = "real"`; `campaign.results_tables` reports real rows in their own table
  (`oracle` shown as `expert`) and keeps them out of the hidden-physics tables and the PSNR
  figure.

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
`pvc_overrides` would clip it).

**Cost.** The default budget of a 32 × 32 × 16 field is 2120 steps; one step costs about the
same as a `thermal_psf` step (1060 steps), so an experiment takes ≈ 2 × `thermal_psf`: back to
back on one shared GPU, 213 s (205 s inversion, 97 ms per step) between two `thermal_psf`
oracle runs of 106 s and 129 s (93 and 114 ms per step).
On a fully loaded GPU the expert took 291–302 s. The window was shortened from 48 to 36 s and the
inner iterations from 8 to 6 for this (with 48 s and 8 iterations: 418–433 s on the loaded
GPU).

**Reference models** (default size, seeds 0–2, `run_campaign(["real_pvc_thermography"],
["literal", "oracle"], seeds=3)`; deterministic per seed):

| model | IoU 2-D | Dice 2-D | holes found | precision / recall | χ_holdout |
|---|---|---|---|---|---|
| literal | 0 | 0 | 0 / 10 | — / 0 | 2705–2708 |
| expert | 0.352 / 0.374 / 0.404 | 0.521 / 0.544 / 0.576 | 9 / 8 / 8 | 0.36–0.45 / 0.81–0.93 | 3.69 / 3.35 / 3.49 |

The literal model (no conversion to counts) cannot leave a flat field. The expert's estimates
agree with the recording: flash tilts −4.7 % / +7.8 % across the window, offset 7782 counts with a
+27…+37-count bowl, gain 3581 counts per unit of the flash's initial profile. Ablations on seed 0
(same discretization): NeFTY App. H as published (uniform flash, scalar offset) IoU 0.16, 3 / 10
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

* χ stays well above the noise floor for every model (best 3.3–3.7, residual structure ≈ 0.8):
  the early transient on 0.31-mm cells (≈ 2 % at 1–2 s), the camera pattern beyond a quadratic
  surface (≈ 11 counts) and the flash timing. `fit_ok` is never reached; agents compare χ,
  structure and the figures.
* `HeatOperator(robin_h=...)` is a float: a model cannot estimate the loss coefficient by
  gradient (only bracket it over experiments, or replace it by a separable cooling rate). A
  trainable coefficient would make the loss a fittable mechanism.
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
