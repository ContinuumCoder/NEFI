"""nefi.scientist: the shared noise map estimated from the data (noise level function).

The estimator on synthetic data with known noise (constant, signal-dependent, integer-valued, a
3-D stack, the small-data fallback), an end-to-end experiment on a task with unknown
signal-dependent noise fitted with ``NOISE = "auto"``, the shared reference of a model with its
own ``NOISE``, and tasks with known noise whose evidence is unchanged (CPU, seconds).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from nefi.scientist import HoldoutSpec, Task, TaskData
from nefi.scientist.noise import QUANTIZATION_SIGMA, estimate_noise_level_function


def _smooth(n: int) -> np.ndarray:
    u = np.linspace(-1.0, 1.0, n)
    yy, xx = np.meshgrid(u, u, indexing="ij")
    return 10.0 + 3.0 * np.exp(-(xx**2 + yy**2) / 0.5) + 1.5 * xx * yy


# =============================================================================================
# the estimator
# =============================================================================================
def test_constant_gaussian_noise_on_a_smooth_image():
    rng = np.random.default_rng(0)
    y = _smooth(128) + 0.1 * rng.standard_normal((128, 128))
    nlf = estimate_noise_level_function(y)
    assert not nlf.fallback and nlf.axes == [0, 1]
    smap = nlf.sigma_map(y)
    assert smap.shape == y.shape
    assert np.all(np.abs(smap / 0.1 - 1.0) < 0.10)
    assert nlf.global_rms == pytest.approx(0.1, rel=0.10)
    assert nlf.constant, nlf.flatness  # flat within its own uncertainty


def test_signal_dependent_noise_on_an_image_with_edges():
    rng = np.random.default_rng(1)
    n, g = 256, 2.0
    u = np.linspace(0.0, 1.0, n)
    clean = np.broadcast_to(50.0 + 900.0 * u[None, :] ** 1.5, (n, n)).copy()
    clean[60:120, 40:200] += 300.0  # a raised block: edges along both axes
    clean[180:230, 150:240] *= 0.5
    y = clean + np.sqrt(g * clean) * rng.standard_normal((n, n))
    nlf = estimate_noise_level_function(y)
    assert not nlf.constant and 8 <= nlf.levels.size <= 12
    truth = np.sqrt(g * nlf.levels)
    assert np.all(np.abs(nlf.sigmas / truth - 1.0) < 0.15), (nlf.levels, nlf.sigmas, truth)
    smap = nlf.sigma_map(y)
    rel = np.median(np.abs(smap / np.sqrt(g * clean) - 1.0))
    assert rel < 0.15
    rows = nlf.rows()
    assert len(rows) == nlf.levels.size and set(rows[0]) == {"level", "sigma", "n"}
    from nefi.scientist.mechanisms import poisson_gaussian_from_levels

    fit = poisson_gaussian_from_levels(rows)
    assert fit is not None and fit["gain"] == pytest.approx(g, rel=0.2)


def test_integer_data_keep_the_quantization_floor():
    rng = np.random.default_rng(2)
    clean = np.round(_smooth(96) * 10.0)
    y = clean + np.round(0.05 * rng.standard_normal(clean.shape))  # mostly exact integers
    nlf = estimate_noise_level_function(y)
    assert nlf.integer
    assert np.all(nlf.sigma_map(y) >= QUANTIZATION_SIGMA - 1e-12)
    assert np.all(nlf.sigmas >= QUANTIZATION_SIGMA - 1e-12)


def test_a_three_dimensional_stack():
    rng = np.random.default_rng(3)
    base = _smooth(64)
    stack = np.stack([base * (1.0 + 0.02 * k) for k in range(8)])
    y = stack + 0.2 * rng.standard_normal(stack.shape)
    nlf = estimate_noise_level_function(y)
    assert nlf.axes == [0, 1, 2]
    smap = nlf.sigma_map(y)
    assert smap.shape == y.shape and np.all(np.abs(smap / 0.2 - 1.0) < 0.10)


def test_small_data_fall_back_to_the_global_estimate():
    from nefi.scientist.runner import data_noise, global_sigma

    rng = np.random.default_rng(4)
    y = _smooth(12) + 0.1 * rng.standard_normal((12, 12))
    nlf = estimate_noise_level_function(y)
    assert nlf.fallback and nlf.constant and np.all(nlf.sigma_map(y) == nlf.sigma_constant)
    task = Task(name="s", brief="b", shape=(12, 12), data=TaskData(torch.as_tensor(y)))
    ref = data_noise(task)
    assert ref.sigma == global_sigma(task)[0] and not ref.per_entry
    assert ref.map.shape == (12, 12) and np.all(ref.map == ref.sigma)
    known = Task(
        name="k", brief="b", shape=(12, 12), data=TaskData(torch.as_tensor(y), noise_std=0.1)
    )
    assert data_noise(known).map is None and data_noise(known).sigma == 0.1


# =============================================================================================
# experiments
# =============================================================================================
N, M = 16, 64
GAIN = 1.0
_UPSAMPLE = '''"""A camera that samples a smooth scene on a 4x finer grid (bilinear)."""
import torch

PRIOR = "nonnegative"
NOISE = {noise}
REPRESENTATION = "grid"


def forward(x, p):
    return torch.nn.functional.interpolate(
        x[None, None], size=({m}, {m}), mode="bilinear", align_corners=True
    )[0, 0]
'''


def _model(noise: str = '"auto"') -> str:
    return _UPSAMPLE.format(noise=noise, m=M)


def _scene() -> torch.Tensor:
    u = torch.linspace(-1.0, 1.0, N)
    yy, xx = torch.meshgrid(u, u, indexing="ij")
    return 20.0 + 600.0 * torch.exp(-((xx - 0.2) ** 2 + (yy + 0.1) ** 2) / 0.3) + 100.0 * (xx + 1)


def _signal_task(**kw) -> Task:
    clean = torch.nn.functional.interpolate(
        _scene()[None, None], size=(M, M), mode="bilinear", align_corners=True
    )[0, 0]
    noise = torch.randn(M, M, generator=torch.Generator().manual_seed(0))
    y = clean + torch.sqrt(GAIN * clean) * noise
    return Task(
        name="shot",
        brief="b",
        shape=(N, N),
        data=TaskData(y, **kw),
        holdout=HoldoutSpec(kind="random", fraction=0.1, seed=0),
        budget=400,
    )


def _run(task: Task, source: str, tmp_path, name: str):
    from nefi.scientist.runner import run_job
    from nefi.scientist.sandbox import MODEL_FILE, Job

    work = tmp_path / name
    work.mkdir()
    (work / MODEL_FILE).write_text(source)
    job = Job(model_id="v1", task_dir=str(task.save(tmp_path / f"{name}_task")), device="cpu",
              figures=False)  # fmt: skip
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        return run_job(work, job), work
    finally:
        torch.use_deterministic_algorithms(deterministic)


def test_unknown_signal_dependent_noise_end_to_end(tmp_path):
    from nefi.scientist.bench.evaluate import predictive_chi, reference_sigma
    from nefi.scientist.runner import data_noise, data_sigma, global_sigma
    from nefi.scientist.screening import screen

    task = _signal_task()
    ref = data_noise(task)
    assert ref.per_entry and ref.map.shape == (M, M)
    sigma, source, estimated, _ = data_sigma(task)
    assert estimated and "noise level function" in source and sigma == pytest.approx(ref.sigma)
    packet, work = _run(task, _model(), tmp_path, "auto")
    assert packet.ok and "noise map of the data" in packet.run.decisions["noise"]
    # the map judges the fit and never weights it: "auto" fits with nefi's one global level,
    # and the evidence reports the χ under that level beside the χ under the map
    assert "one noise level" in packet.run.decisions["noise"]
    assert packet.own_noise is not None and packet.sigma_data == pytest.approx(ref.sigma)
    assert packet.sigma_own_noise == pytest.approx(global_sigma(task)[0])
    assert 0.85 <= packet.chi_holdout <= 1.15, packet.verdict
    assert packet.accepted, packet.verdict
    with np.load(work / "recon.npz") as z:
        np.testing.assert_allclose(z["sigma_map"], ref.map)
        data, pred, fit = z["data"], z["prediction"], z["fit"].astype(bool)
        rec = {k: z[k] for k in z.files}
    chi = float(np.sqrt(np.mean(((data - pred) / ref.map)[fit] ** 2)))
    assert packet.chi_fit == pytest.approx(chi, rel=1e-6)
    # the benchmark's predictive χ and the screen use the same map
    np.testing.assert_allclose(reference_sigma(task), ref.map)
    assert predictive_chi(rec, reference_sigma(task))[0] == pytest.approx(packet.chi_holdout)
    assert screen(work / "recon.npz")["baseline"]["chi_holdout"] == pytest.approx(
        packet.chi_holdout, rel=1e-3
    )
    # one global σ would judge the weak-signal entries far below the noise floor; the map not
    weak = (data < np.median(data)) & (rec["observed"] > 0)
    flat = float(np.sqrt(np.mean(((data - pred) / sigma)[weak] ** 2)))
    mapped = float(np.sqrt(np.mean(((data - pred) / ref.map)[weak] ** 2)))
    assert flat < 0.75 and 0.8 < mapped < 1.2 and not math.isclose(flat, mapped, rel_tol=0.1)


def test_a_model_noise_fits_but_the_shared_map_judges(tmp_path):
    from nefi.scientist.runner import data_noise

    task = _signal_task()
    ref = data_noise(task)
    packet, work = _run(task, _model("5.0"), tmp_path, "float")
    assert packet.ok and packet.own_noise == "gaussian (σ = 5)"
    with np.load(work / "recon.npz") as z:
        data, pred, fit = z["data"], z["prediction"], z["fit"].astype(bool)
    assert packet.chi_fit == pytest.approx(
        float(np.sqrt(np.mean(((data - pred) / ref.map)[fit] ** 2))), rel=1e-6
    )
    assert packet.chi_fit_own_noise == pytest.approx(
        float(np.sqrt(np.mean((data - pred)[fit] ** 2))) / 5.0, rel=1e-6
    )
    assert packet.chi_holdout_own_noise is not None
    view = packet.agent_view()
    assert {"own_noise", "chi_fit_own_noise", "chi_holdout_own_noise"} <= set(view)
    assert "shared noise map" in packet.run.decisions["noise"]


def test_known_noise_evidence_is_unchanged(tmp_path):
    from nefi.scientist.evidence import compute_evidence

    task = _signal_task(noise_std=12.0)
    packet, work = _run(task, _model(), tmp_path, "known")
    assert packet.ok and packet.sigma_source == "known" and packet.sigma == 12.0
    assert packet.own_noise is None and packet.chi_fit_own_noise is None
    with np.load(work / "recon.npz") as z:
        data, pred = z["data"], z["prediction"]
        obs, hold = z["observed"].astype(bool), z["holdout"].astype(bool)
        assert z["sigma_map"].size == 0 and float(z["sigma"]) == 12.0
    fit = obs & ~hold
    assert packet.chi_fit == pytest.approx(
        float(np.sqrt(np.mean((data - pred)[fit] ** 2))) / 12.0, rel=1e-9
    )
    # the evidence of the same prediction, built without the shared map, is identical
    again = compute_evidence(model_id="v1", y=data, pred=pred, observed=obs, holdout=hold,
                             sigma=12.0, sigma_source="known", noise_model="auto")  # fmt: skip
    for k in ("chi_fit", "chi_holdout", "rmse_fit", "rmse_holdout", "sigma", "accepted"):
        assert getattr(again, k) == getattr(packet, k), k
    assert again.structure == packet.structure
