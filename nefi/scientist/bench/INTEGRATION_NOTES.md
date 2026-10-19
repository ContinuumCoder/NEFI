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
