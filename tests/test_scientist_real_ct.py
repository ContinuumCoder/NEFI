"""Tests of the real micro-CT tasks of the benchmark (``real_walnut_ct``, ``real_lotus_ct``).

The task builders run on small synthetic fan-beam scans (CPU, seconds); the recorded FIPS files
are only read by the ``slow`` tests, which skip when ``$NEFI_DATA`` does not hold them.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import nefi
from nefi.physics.fanbeam import FanBeamOperator
from nefi.scientist.bench import campaign as C
from nefi.scientist.bench import tasks as T
from nefi.scientist.bench.baselines import expert_source, reference_source
from nefi.scientist.bench.evaluate import check_rubric, ct_support_metrics, evaluate
from nefi.scientist.model_spec import NuisanceForward, load_module, validate
from nefi.scientist.task import HIDDEN_FILES, Task

# synthetic scans: 32 detector pixels of 1 mm in bins of 2, 12 projections over a turn
WALNUT_TEST = {"pixel_mm": 1.0, "bin": 2, "step_deg": 30.0, "open_bins": 1}
LOTUS_TEST = {
    "pixel_mm": 1.0,
    "bin": 2,
    "n": 16,
    "full_views": 36,
    "view_stride": 3,
    "air_px": 2,
    "open_bins": 1,
    "reference_bin": 1,
    "reference_shift_mm": 0.0,
    "reference_iters": 20,
    "reference_tv": 1e-6,
}
I0 = 1000.0
LEAKS = ("log", "beer", "lambert", "expon", "i0", "open beam", "open-beam", "dark", "flat-field",
         "flat field", "harden", "centre of rotation", "center of rotation", "scatter")  # fmt: skip


def _phantom(n: int, pixel: float, scale: float) -> torch.Tensor:
    """A disc with a dense off-centre insert and an air hole (1/mm), area-sampled, float64."""
    ss = 4
    c = ((torch.arange(n * ss, dtype=torch.float64) + 0.5) / ss - 0.5 * n) * pixel
    r0, r1 = torch.meshgrid(c, c, indexing="ij")
    img = 0.05 * ((r0**2 + r1**2) <= (scale * 0.62) ** 2).double()
    img = img + 0.05 * (((r0 - 0.2 * scale) ** 2 + (r1 + 0.15 * scale) ** 2) <= (0.15 * scale) ** 2)
    img = img * ~(((r0 + 0.25 * scale) ** 2 + (r1 - 0.2 * scale) ** 2) <= (0.12 * scale) ** 2)
    return img.reshape(n, ss, n, ss).mean((1, 3))


def _scan(fod: float, fdd: float, n_px: int, views: int, step_deg: float, pitch: float, img):
    pixel = pitch * fod / fdd
    op = FanBeamOperator(
        nefi.Domain.from_spacing(img.shape, pixel),
        angles_deg=[-step_deg * k for k in range(views)],
        fod=fod,
        fdd=fdd,
        n_det=n_px,
        det_pitch=pitch,
    )
    with torch.no_grad():
        return op({"mu": img}).T.numpy()  # (pixels, views), detector-major like the files


@pytest.fixture(scope="module")
def walnut_bundle():
    c = {**T.REAL_CT["walnut"], **WALNUT_TEST}
    pixel = c["pixel_mm"] * c["fod"] / c["fdd"]
    mu = _phantom(32, pixel, 0.5 * 32 * pixel)
    line = _scan(c["fod"], c["fdd"], 32, 12, 30.0, c["pixel_mm"], mu)
    rng = np.random.default_rng(0)
    raw = I0 * np.exp(-line) + rng.normal(0.0, 1.0, line.shape)
    reference = 5000.0 + 1e5 * mu.numpy()  # arbitrary units and air level, like FBP1200
    return T.walnut_task_from_arrays(raw, reference, 0, "default", overrides=WALNUT_TEST), mu


@pytest.fixture(scope="module")
def lotus_bundle():
    c = {**T.REAL_CT["lotus"], **LOTUS_TEST}
    pixel = c["pixel_mm"] * c["fod"] / c["fdd"]
    mu = _phantom(32, pixel, 0.5 * 32 * pixel) * 0.5
    line = _scan(c["fod"], c["fdd"], 32, 36, 10.0, c["pixel_mm"], mu)
    sino = line + 0.05 + np.random.default_rng(1).normal(0.0, 0.002, line.shape)
    return T.lotus_task_from_arrays(sino, 0, "default", overrides=LOTUS_TEST), mu


# =============================================================================================
# registration and the task builders
# =============================================================================================
def test_real_ct_tasks_are_registered_outside_the_default_grid():
    for name in ("real_walnut_ct", "real_lotus_ct"):
        assert name in T.task_names() and name in T.REAL_TASK_NAMES
        assert name not in T.TASK_NAMES and C.public_name(name).startswith("microct_")
    assert T.REAL_CT["walnut"]["path"] == ("fips", "walnut")


def test_walnut_task_from_a_synthetic_scan(walnut_bundle):
    b, mu = walnut_bundle
    assert tuple(b.y.shape) == (12, 16) and b.shape == (16, 16)
    assert 0.3 * I0 < float(b.y.min()) and float(b.y.max()) < 1.01 * I0  # binned readings
    assert b.truth_params == {} and b.mechanism == "real instrument; not planted"
    assert b.rubric["real"] is True and b.rubric["metrics"] == "ct_support"
    # the reference: averaged onto the task grid, air removed, scaled to 1/mm by the readings
    truth = mu.reshape(16, 2, 16, 2).mean((1, 3))
    gt = b.gt.double()
    assert b.meta["reference_scale"] == pytest.approx(1e-5, rel=0.1)
    assert float(torch.corrcoef(torch.stack([gt.ravel(), truth.ravel()]))[0, 1]) > 0.99
    assert float(gt.min()) >= 0.0 and 0.2 < float(b.arrays["support"].mean()) < 0.9
    task = b.to_task()
    assert task.name == "microct_walnut" and task.hidden.extra["expert_source"] == b.oracle_source
    assert expert_source(b) == reference_source(task) == b.oracle_source
    assert task.hidden.extra["reference_source"] == b.oracle_source
    assert task.data.noise_std is None and task.data.noise_model is None  # the brief says nothing
    # whole projections are held out: views 3 and 9 of the 12
    hold = task.holdout_mask()
    assert [k for k in range(12) if hold[k].all()] == [3, 9] and int(hold.sum()) == 2 * 16
    assert task.real_data and task.summary()["holdout_kind"] == "slices"
    assert "2 of 12 (indices 3, 9;" in task.summary()["holdout"]


@pytest.mark.parametrize("which", ["walnut", "lotus"])
def test_briefs_state_the_geometry_and_hide_the_instrument_physics(
    which, walnut_bundle, lotus_bundle
):
    b = (walnut_bundle if which == "walnut" else lotus_bundle)[0]
    text = b.brief.lower()
    assert not [w for w in LEAKS if w in text], [w for w in LEAKS if w in text]
    assert "fan-beam projector" in text and "full turn" in text and "kv" in text
    assert f"data shape {tuple(b.y.shape)}" in text and "1/mm, non-negative" in text
    assert not any(k.lower() in ("i0", "dark", "offset", "open_beam") for k in b.known)


@pytest.mark.parametrize("which", ["walnut", "lotus"])
def test_brief_code_runs_as_written(which, walnut_bundle, lotus_bundle):
    b = (walnut_bundle if which == "walnut" else lotus_bundle)[0]
    (ex,) = b.meta["code_examples"]
    ns = {"nefi": nefi, "torch": torch}
    for var, shape in ex["given"].items():
        ns[var] = torch.rand(*shape)
    *setup, call = ex["code"]
    for stmt in ex["code"]:
        assert stmt in b.brief, stmt
    for stmt in setup:
        exec(stmt, ns)
    out = eval(call, ns)
    assert tuple(out.shape) == tuple(ex["returns"]) == tuple(b.y.shape)
    assert f"shape {tuple(ex['returns'])}" in b.brief


def _predict(source: str, x: torch.Tensor) -> torch.Tensor:
    spec = validate(source)
    nf = NuisanceForward(load_module(source, filename="model_test.py").forward, spec.params)
    with torch.no_grad():
        return nf(x.float())


def test_reference_models_and_the_recorded_mechanisms(walnut_bundle, lotus_bundle):
    from nefi.scientist import data_context

    wb, mu = walnut_bundle
    lb, _ = lotus_bundle
    for b in (wb, lb):
        for src in (b.literal_source, b.oracle_source):
            with data_context.recording(b.y):  # the walnut reference reads I0 off the data
                assert tuple(_predict(src, b.gt).shape) == tuple(b.y.shape)
        assert check_rubric(b.rubric, b.literal_source, {})["mechanism"] == "missing"
    # the walnut expert reproduces the synthetic readings (Beer-Lambert, I0 off the outer bins)
    with data_context.recording(wb.y):
        pred = _predict(wb.oracle_source, mu.reshape(16, 2, 16, 2).mean((1, 3)))
    assert float((pred - wb.y).norm() / wb.y.norm()) < 0.03

    def present(rubric, src):
        return {c["id"] for c in check_rubric(rubric, src, {})["structure"] if c["passed"]}

    assert present(wb.rubric, wb.oracle_source) == {
        "transmission",
        "open_beam",
        "offset",
        "centre_of_rotation",
        "beam_hardening",
        "detector_blur",
    }
    assert {"offset", "centre_of_rotation"} <= present(lb.rubric, lb.oracle_source)
    blur = lb.literal_source.replace(
        'return FANBEAM({"mu": x})',
        'return torch.nn.functional.conv1d(FANBEAM({"mu": x})[:, None], KERNEL, padding=1)[:, 0]',
    )
    assert present(lb.rubric, blur) == {"detector_blur"}
    assert present(lb.rubric, lb.literal_source) == set()


def test_lotus_task_and_its_reference(lotus_bundle):
    b, mu = lotus_bundle
    assert tuple(b.y.shape) == (12, 16) and b.shape == (16, 16)
    assert 0.04 < float(b.y.min()) < 0.06  # the exported data carry their air level
    truth = mu.reshape(16, 2, 16, 2).mean((1, 3))
    corr = torch.corrcoef(torch.stack([b.gt.double().ravel(), truth.ravel()]))[0, 1]
    assert float(corr) > 0.95 and float(b.gt.min()) >= 0.0
    assert "air_offset" in b.oracle_source and "TV-regularized" in b.meta["reference"]
    # a reference passed in is used as is (averaged onto the task grid)
    ref = np.kron(truth.numpy(), np.ones((2, 2)))
    b2 = T.lotus_task_from_arrays(
        np.full((32, 36), 0.05), 0, "default", reference=ref, overrides=LOTUS_TEST
    )
    expected = truth.clamp_min(0) * torch.as_tensor(T._disc(16))
    assert torch.allclose(b2.gt.double(), expected, atol=1e-6)


def test_support_metric_scale_and_sign(walnut_bundle):
    task = walnut_bundle[0].to_task()
    gt = task.hidden.field("x").numpy().astype(np.float64)
    m = ct_support_metrics(task, gt)
    assert (
        math.isinf(m["psnr"])
        and m["ssim"] == pytest.approx(1.0)
        and m["scale"] == pytest.approx(1.0)
    )
    m3 = ct_support_metrics(task, 3.0 * gt)
    assert math.isinf(m3["psnr"]) and m3["scale"] == pytest.approx(1.0 / 3.0)
    neg = ct_support_metrics(task, -gt)  # inverted contrast earns nothing: scored as zeros
    assert neg["scale"] == 0.0
    assert neg["psnr"] == pytest.approx(ct_support_metrics(task, np.zeros_like(gt))["psnr"])
    noisy = ct_support_metrics(
        task, gt + 0.002 * np.random.default_rng(0).standard_normal(gt.shape)
    )
    assert 20.0 < noisy["psnr"] < 60.0 and 0.0 < noisy["ssim"] < 1.0
    assert 0.0 < m["support_fraction"] < 1.0


def test_save_load_keeps_the_reference_hidden(walnut_bundle, tmp_path):
    task = walnut_bundle[0].to_task()
    d = task.save(tmp_path / "full")
    assert all((d / f).is_file() for f in HIDDEN_FILES)
    public = Task.load(d, hidden=False)
    assert public.hidden is None and public.name == "microct_walnut"
    loaded = Task.load(d)
    assert torch.allclose(loaded.hidden.arrays["support"], task.hidden.arrays["support"])
    assert loaded.hidden.extra["expert_source"] == task.hidden.oracle_source


def test_fixed_runs_are_scored_against_the_reference(walnut_bundle, tmp_path):
    from nefi.scientist.runner import run_job
    from nefi.scientist.sandbox import EVIDENCE_FILE, MODEL_FILE, Job

    b = walnut_bundle[0]
    task = b.to_task()
    task_dir = task.public().save(tmp_path / "task", include_hidden=False)
    deterministic = torch.are_deterministic_algorithms_enabled()
    rows = []
    for cond, src in (("literal", b.literal_source), ("oracle", b.oracle_source)):
        work = tmp_path / cond / "experiment"
        work.mkdir(parents=True)
        (work / MODEL_FILE).write_text(src)
        job = Job(model_id=cond, task_dir=str(task_dir), seed=0, device="cpu", budget=60,
                  figures=False)  # fmt: skip
        try:
            packet = run_job(work, job)
        finally:
            torch.use_deterministic_algorithms(deterministic)
        (work / EVIDENCE_FILE).write_text(packet.to_json())
        res = evaluate(task, work, source=src)
        assert res["ok"] and res["mechanism"] == "real" and math.isfinite(res["psnr"])
        assert 0.0 <= res["support_fraction"] <= 1.0 and "fit_ok" in res
        res.update(condition=cond, seed=0, model="", driver="fixed")
        rows.append(res)
    assert rows[0]["mechanisms_present"] == []
    assert "centre_of_rotation" in rows[1]["mechanisms_present"]
    assert rows[1]["psnr"] > rows[0]["psnr"]
    text = C.results_tables(rows)
    assert "### Real instrument data" in text and "| real_walnut_ct | reference |" in text
    assert "### Mechanism" not in text


# =============================================================================================
# the recorded scans (local data only)
# =============================================================================================
@pytest.mark.slow
@pytest.mark.skipif(
    not T.data_available("fips", "walnut", "FullSizeSinograms.mat"),
    reason="FIPS walnut files not found under $NEFI_DATA/fips/walnut",
)
def test_recorded_walnut_builds_the_task(tmp_path):
    b = T.generate("real_walnut_ct", 0, "default")
    assert tuple(b.y.shape) == (120, 164) and b.shape == (164, 164)
    assert 800.0 < float(b.y.min()) and float(b.y.max()) < 2300.0  # raw detector readings
    assert 0.03 < float(b.gt.max()) < 0.07 and 0.3 < float(b.arrays["support"].mean()) < 0.6
    assert "164 bins of 0.7 mm" in b.brief
    d = b.to_task().save(tmp_path / "task")
    assert Task.has_hidden(d) and Task.load(d, hidden=False).hidden is None


@pytest.mark.slow
@pytest.mark.skipif(
    not T.data_available("fips", "walnut", "Data82.mat"),
    reason="FIPS walnut system matrix not found under $NEFI_DATA/fips/walnut",
)
def test_projector_matches_the_walnut_system_matrix():
    """The dataset's sparse matrix A (82 x 82 grid, 82 bins of 1.4 mm) against the projector with
    the brief's convention: same rays, same units (mm), no shift."""
    from scipy.io import loadmat

    a = loadmat(T.data_root("fips", "walnut", "Data82.mat"), variable_names=["A"])["A"].tocsr()
    n, pitch = 82, 1.4
    op = FanBeamOperator(nefi.Domain.from_spacing((n, n), pitch * 110.0 / 300.0),
                         angles_deg=[-3.0 * k for k in range(120)], fod=110.0, fdd=300.0,
                         n_det=n, det_pitch=pitch)  # fmt: skip
    rng = np.random.default_rng(0)
    img = np.clip(rng.standard_normal((n, n)), 0, None) * T._disc(n)
    from scipy.ndimage import gaussian_filter

    img = gaussian_filter(img, 2.0)
    ya = (a @ img.reshape(-1, order="F")).reshape(120, n)
    with torch.no_grad():
        yo = op({"mu": torch.as_tensor(img)}).numpy()
    assert np.corrcoef(ya.ravel(), yo.ravel())[0, 1] > 0.9998
    assert float((yo * ya).sum() / (yo * yo).sum()) == pytest.approx(1.0, abs=5e-3)


@pytest.mark.slow
@pytest.mark.skipif(
    not T.data_available("fips", "lotus", "sinogram.mat"),
    reason="FIPS lotus files not found under $NEFI_DATA/fips/lotus",
)
def test_recorded_lotus_builds_the_task():
    b = T.generate("real_lotus_ct", 0, "default")
    assert tuple(b.y.shape) == (120, 140) and b.shape == (128, 128)
    assert 0.0 < float(b.y.min()) < 0.1 and 2.0 < float(b.y.max()) < 3.0  # log-transformed data
    assert 0.05 < float(b.gt.max()) < 0.2 and 0.3 < float(b.arrays["support"].mean()) < 0.7
