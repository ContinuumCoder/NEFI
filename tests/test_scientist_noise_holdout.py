"""nefi.scientist: signal-dependent noise models, whole-slice hold-out and the predictive χ.

Tiny tasks on the CPU (seconds): the ``NOISE`` dict of the model-file contract (validation, the
weighted data term and its discrepancy stop in the runner, χ with σ of the prediction), a task's
declared noise model, the per-slice χ of a whole-slice hold-out, the real-data paragraph of the
task prompt, and the model-independent predictive χ of the benchmark.
"""

from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest
import torch

from nefi.errors import ConfigError
from nefi.scientist import HoldoutSpec, Task, TaskData, validate
from nefi.scientist.evidence import compute_evidence, noise_sigma, sigma_map
from nefi.scientist.model_spec import check_source, noise_label, parse_noise
from nefi.scientist.prompts import system_prompt, task_prompt

N = 16
HEADER = '"""h"""\nimport torch\n'
AFFINE = {"kind": "affine", "a": 0.5, "b": 0.02}


def _model(noise: str, body: str = "return x", prior: str = "nonnegative") -> str:
    return (
        f'{HEADER}PRIOR = "{prior}"\nNOISE = {noise}\nREPRESENTATION = "grid"\n\n\n'
        f"def forward(x, p):\n    {body}\n"
    )


def _run(task: Task, source: str, tmp_path, name: str = "exp", budget: int = 200):
    from nefi.scientist.runner import run_job
    from nefi.scientist.sandbox import EVIDENCE_FILE, MODEL_FILE, Job

    task_dir = task.save(tmp_path / f"{name}_task")
    work = tmp_path / name
    work.mkdir()
    (work / MODEL_FILE).write_text(source)
    job = Job(model_id="v1", task_dir=str(task_dir), device="cpu", budget=budget, figures=False)
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        packet = run_job(work, job)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    (work / EVIDENCE_FILE).write_text(packet.to_json())
    return packet, work


def _affine_task(**kw) -> Task:
    """A smooth 16 × 16 image of 10–100 counts with noise σ = 0.5 + 0.02·signal."""
    g = torch.Generator().manual_seed(0)
    yy, xx = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
    clean = 10.0 + 90.0 * torch.exp(-((yy - 7.5) ** 2 + (xx - 7.5) ** 2) / 40.0)
    sigma = AFFINE["a"] + AFFINE["b"] * clean
    y = clean + sigma * torch.randn(N, N, generator=g)
    return Task(name="affine", brief="b", shape=(N, N), data=TaskData(y, **kw), budget=200)


# =============================================================================================
# the model-file contract
# =============================================================================================
def test_noise_dicts_validate_and_normalize():
    assert parse_noise({"kind": "affine", "a": 2, "b": 0.01}) == (
        {"kind": "affine", "a": 2.0, "b": 0.01},
        [],
    )
    pg = {"kind": "POISSON_GAUSSIAN", "gain": 0.5, "read": 3}
    assert parse_noise(pg)[0] == {"kind": "poisson_gaussian", "gain": 0.5, "read": 3.0}
    assert parse_noise("Huber") == ("robust", []) and parse_noise(2.5) == (2.5, [])
    spec = validate(_model(json.dumps(AFFINE)))
    assert spec.noise == AFFINE and spec.summary()["noise"] == AFFINE
    assert noise_label(spec.noise) == "affine (a=0.5, b=0.02)"
    for bad, msg in (
        ({"kind": "affine", "a": -1.0, "b": 0.1}, ">= 0"),
        ({"kind": "affine", "a": 1.0}, "missing ['b']"),
        ({"kind": "affine", "a": 1.0, "b": 0.0, "c": 2.0}, "unknown ['c']"),
        ({"kind": "affine", "a": 0.0, "b": 0.0}, "cannot all be zero"),
        ({"kind": "gamma", "a": 1.0}, "'kind' must be one of"),
        ({"kind": "poisson_gaussian", "gain": "1", "read": 1.0}, "'gain' must be"),
    ):
        spec, errors = check_source(_model(json.dumps(bad)))
        assert spec is None and any(msg in e for e in errors), (bad, errors)
    _, errors = check_source(_model('"laplace"'))
    assert any("affine" in e and "poisson_gaussian" in e for e in errors)


def test_signal_dependent_sigma_maps():
    level = np.array([-10.0, 0.0, 100.0, 400.0])
    np.testing.assert_allclose(noise_sigma(AFFINE, level), [0.7, 0.5, 2.5, 8.5])
    pg = {"kind": "poisson_gaussian", "gain": 0.25, "read": 2.0}
    np.testing.assert_allclose(noise_sigma(pg, level), [2.0, 2.0, np.sqrt(29.0), np.sqrt(104.0)])
    # a model whose σ could vanish is floored relative to its fitted median
    s = noise_sigma({"kind": "affine", "a": 0.0, "b": 1.0}, np.array([0.0, 1.0, 2.0]))
    assert s[0] > 0 and s[0] == pytest.approx(1e-3)
    s_map, rep, source = sigma_map("affine", level, 1.0, None, noise_params={"a": 0.5, "b": 0.02})
    assert rep == pytest.approx(float(np.sqrt(np.mean(s_map**2)))) and source.startswith("affine")
    const, rep_c, src_c = sigma_map("auto", level, 3.0)
    assert (const == 3.0).all() and rep_c == 3.0 and src_c is None


def test_affine_noise_weights_the_fit_and_chi(tmp_path):
    from nefi.scientist.runner import data_sigma

    task = _affine_task()
    packet, work = _run(task, _model(json.dumps(AFFINE)), tmp_path)
    assert packet.ok and packet.noise_model == "affine"
    assert packet.noise_params == {"a": 0.5, "b": 0.02}
    assert "weighted least squares" in packet.run.decisions["noise"]
    assert "weighted discrepancy stop" in packet.run.decisions["curriculum"]
    # the task's noise is not known: χ uses the shared reference of the data (too few entries
    # for a noise level function: nefi's global σ), the χ under the model's NOISE is beside it
    sigma = data_sigma(task)[0]
    assert packet.sigma_data == pytest.approx(sigma) and packet.sigma == pytest.approx(sigma)
    assert packet.own_noise.startswith("affine σ = a + b·|prediction|")
    with np.load(work / "recon.npz") as z:
        pred, data, fit = z["prediction"], z["data"], z["fit"].astype(bool)
        assert str(z["noise_model"]) == "affine"
        assert json.loads(str(z["noise_params"])) == {"a": 0.5, "b": 0.02}
    assert packet.chi_fit == pytest.approx(
        float(np.sqrt(np.mean((data - pred)[fit] ** 2))) / sigma, rel=1e-6
    )
    s = AFFINE["a"] + AFFINE["b"] * np.abs(pred)
    chi = float(np.sqrt(np.mean(((data - pred) / s)[fit] ** 2)))
    assert packet.chi_fit_own_noise == pytest.approx(chi, rel=1e-6)
    # a free grid reaches the weighted noise floor of its own NOISE and stops there
    assert packet.run.stop == ["discrepancy"] and packet.chi_fit_own_noise <= 1.0 + 1e-6
    view = packet.agent_view()
    assert view["noise_params"] == {"a": 0.5, "b": 0.02} and "sigma_data" in view
    assert view["chi_fit_own_noise"] == pytest.approx(chi, rel=1e-3)
    # with the noise stated by the task, χ is under that noise model, as before
    declared = _affine_task(noise_model=AFFINE)
    p2, w2 = _run(declared, _model('"auto"'), tmp_path, name="declared")
    assert p2.own_noise is None and p2.sigma_source.startswith("affine σ = a + b·|prediction|")
    with np.load(w2 / "recon.npz") as z:
        pred, data, fit = z["prediction"], z["data"], z["fit"].astype(bool)
        assert z["sigma_map"].shape == data.shape
    s = AFFINE["a"] + AFFINE["b"] * np.abs(pred)
    assert p2.chi_fit == pytest.approx(float(np.sqrt(np.mean(((data - pred) / s)[fit] ** 2))))


def test_weight_data_term_is_worth_one_at_the_start():
    import nefi
    from nefi.measurement import Measurement
    from nefi.scientist.runner import weight_data_term

    task = _affine_task()
    sigma = torch.as_tensor(noise_sigma(AFFINE, task.data.y), dtype=torch.float32)
    meas = Measurement(task.data.y.clone(), noise_std=sigma)
    problem = nefi.from_forward(lambda x: x, meas, (N, N), prior="nonnegative", budget=20,
                                discrepancy=False, device="cpu")  # fmt: skip
    w = weight_data_term(problem)
    term = problem.losses.terms["data"]
    assert term.noise_aware and problem.losses.weights["data"] == w
    with torch.no_grad():
        assert w * float(term(problem.context(None, 1.0))) == pytest.approx(1.0, rel=1e-5)


def test_task_noise_model_round_trip_hint_and_default(tmp_path):
    task = _affine_task(noise_model={"kind": "affine", "a": 0.5, "b": 0.02})
    assert task.data.noise_model == AFFINE
    loaded = Task.load(task.save(tmp_path / "t"))
    assert loaded.data.noise_model == AFFINE
    assert (
        "noise_model" not in Task.load(_affine_task().save(tmp_path / "u")).to_yaml_dict()["data"]
    )
    s = loaded.summary()
    assert s["data"]["noise_model"] == AFFINE
    prompt = task_prompt(s, max_rounds=3)
    assert "noise model as stated for this instrument: affine (a=0.5, b=0.02)" in prompt
    # NOISE = "auto" takes the declared model
    packet, _ = _run(task, _model('"auto"'), tmp_path)
    assert (
        packet.noise_model == "affine"
        and "the task (NOISE = auto)" in packet.run.decisions["noise"]
    )
    for bad in ("auto", 0.3, {"kind": "affine", "a": -1.0, "b": 0.0}):
        with pytest.raises(ConfigError, match="noise_model"):
            TaskData(torch.zeros(4, 4), noise_model=bad)


def test_cheat_sheet_documents_the_noise_models():
    text = system_prompt()
    assert '{"kind": "affine", "a": a, "b": b}' in text
    assert '{"kind": "poisson_gaussian", "gain": g, "read": r}' in text
    assert "σ as a function of\nthe local signal level" in text  # the shared noise map
    assert "no `NOISE` can loosen its own test" in text
    assert "`chi_by_slice`" in text and "`sigma_data`" in text


# =============================================================================================
# whole-slice hold-out
# =============================================================================================
def test_slice_holdout_description_and_mask():
    spec = HoldoutSpec(kind="slices", axis=0, every=6)
    assert spec.slice_indices(120) == list(range(3, 120, 6)) and len(spec.slice_indices(120)) == 20
    text = spec.describe((120, 164))
    assert "20 of 120 (indices 3, 9, 15, 21, …, 117; one in every 6 along axis 0" in text
    assert "3 of 12 (indices 2, 6, 10;" in HoldoutSpec(kind="slices", every=4).describe((12, 8, 8))
    mask = spec.mask((120, 4))
    assert mask[3].all() and not mask[4].any() and int(mask.sum()) == 80
    assert "drawn at random" in HoldoutSpec().describe((10, 10))


def test_per_slice_chi_in_the_evidence():
    rng = np.random.default_rng(0)
    y = rng.standard_normal((12, 20))
    pred = np.zeros_like(y)
    pred[6] = 3.0  # held-out slice 6 is predicted badly
    hold = HoldoutSpec(kind="slices", every=4).mask(y.shape).numpy()
    p = compute_evidence(model_id="v1", y=y, pred=pred, observed=None, holdout=hold, sigma=1.0,
                         sigma_source="known", holdout_kind="slices", slice_axis=0)  # fmt: skip
    assert p.slice_axis == 0 and len(p.chi_slices) == 12
    held = [s["index"] for s in p.chi_slices if s["held_out"]]
    assert held == [2, 6, 10]
    by = {s["index"]: s for s in p.chi_slices}
    assert by[6]["chi"] > 2.5 and by[2]["chi"] < 1.5 and by[0]["n"] == 20
    r = (y - pred)[hold]
    assert p.chi_holdout == pytest.approx(float(np.sqrt(np.mean(r**2))))
    assert "3 held-out slices along axis 0 (worst: slice 6" in p.verdict
    view = p.agent_view()
    assert set(view["chi_by_slice"]["held_out"]) == {"2", "6", "10"}
    assert len(view["chi_by_slice"]["fitted"]) == 9
    assert "chi_by_slice" not in p.agent_view("misfit_only")
    back = type(p).from_dict(json.loads(p.to_json()))
    assert back.chi_slices == p.chi_slices and back.slice_axis == 0
    # many slices: the fitted ones are summarized
    y2 = rng.standard_normal((120, 8))
    hold2 = HoldoutSpec(kind="slices", every=6).mask(y2.shape).numpy()
    p2 = compute_evidence(model_id="v2", y=y2, pred=np.zeros_like(y2), observed=None,
                          holdout=hold2, sigma=1.0, sigma_source="known", slice_axis=0)  # fmt: skip
    fitted = p2.agent_view()["chi_by_slice"]["fitted"]
    assert fitted["n"] == 100 and len(fitted["worst"]) == 3
    assert fitted["min"] <= fitted["median"] <= fitted["max"]


def test_runner_holds_out_whole_slices(tmp_path):
    g = torch.Generator().manual_seed(1)
    y = 5.0 + 0.1 * torch.randn(8, N, generator=g)
    task = Task(name="frames", brief="b", shape=(8, N), data=TaskData(y, noise_std=0.1),
                holdout=HoldoutSpec(kind="slices", axis=0, every=4), budget=150)  # fmt: skip
    packet, work = _run(task, _model('"auto"', prior="nonnegative + smooth"), tmp_path)
    assert packet.ok and packet.holdout_kind == "slices" and packet.slice_axis == 0
    assert [s["index"] for s in packet.chi_slices if s["held_out"]] == [2, 6]
    assert packet.n_holdout == 2 * N
    with np.load(work / "recon.npz") as z:
        assert z["holdout"][2].all() and not z["fit"][2].any() and int(z["slice_axis"]) == 0
        assert str(z["holdout_kind"]) == "slices"


# =============================================================================================
# the task prompt of real data and the predictive χ
# =============================================================================================
def test_real_data_paragraph_states_the_goal_without_mechanisms():
    task = Task(name="scan", brief="A scan.", shape=(N, N), data=TaskData(torch.rand(12, N)),
                holdout=HoldoutSpec(kind="slices", every=6), meta={"real_data": True})  # fmt: skip
    text = task_prompt(task.summary(), max_rounds=12)
    flat = " ".join(text.split())
    assert "recording of a real instrument" in flat and "Use the 12 experiments" in flat
    assert "beat those published methods on both" in flat and "held-out slices" in flat
    assert "`chi_holdout` and its per-slice values" in flat
    assert max(len(line) for line in text.split("Figures:")[1].splitlines()) <= 96
    misfit = task_prompt(task.summary(), max_rounds=12, evidence="misfit_only")
    assert "chi_holdout" not in misfit.split("recording of a real instrument")[1]
    plain = Task(name="sim", brief="A camera.", shape=(N, N), data=TaskData(torch.rand(N, N)))
    assert "real instrument" not in task_prompt(plain.summary(), max_rounds=6)
    for word in ("beam hardening", "offset", "gain", "blur", "scatter", "drift", "dark"):
        assert not re.search(rf"\b{word}\b", text.lower()), word


def test_predictive_chi_is_model_independent(tmp_path):
    from nefi.scientist.bench.evaluate import predictive_chi, reference_sigma

    task = _affine_task(noise_std=1.5)
    assert reference_sigma(task) == 1.5
    rec = {
        "data": np.ones((4, 4)),
        "prediction": np.zeros((4, 4)),
        "holdout": np.eye(4, dtype=bool),
    }
    assert predictive_chi(rec, 2.0) == (pytest.approx(0.5), pytest.approx(1.0))
    assert predictive_chi({**rec, "prediction": np.zeros(0)}, 1.0) == (None, None)
    assert predictive_chi({**rec, "holdout": np.zeros((4, 4), bool)}, 1.0) == (None, None)
    declared = _affine_task(noise_model=AFFINE)
    s = reference_sigma(declared)
    assert s.shape == (N, N)
    np.testing.assert_allclose(s, noise_sigma(AFFINE, declared.data.y))
    assert math.isfinite(float(np.mean(s)))
