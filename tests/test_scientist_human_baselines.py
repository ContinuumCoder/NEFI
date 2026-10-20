"""The published human methods of the real-instrument tasks as fixed benchmark conditions.

Tiny synthetic recordings on the CPU (seconds): a fan-beam scan of raw readings (walnut-like)
and of exported line integrals (lotus-like), and a flash-thermography recording with a slowly
cooling square defect. The methods run on the fitted entries only and are scored like an
agent's model; the campaign runs them as fixed conditions next to literal and the reference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import nefi
from nefi.baselines.thermography import tsr
from nefi.physics.fanbeam import FanBeamOperator
from nefi.scientist.bench import campaign as C
from nefi.scientist.bench import commands
from nefi.scientist.bench import human as H
from nefi.scientist.bench import tasks as T
from nefi.scientist.bench.evaluate import evaluate

WALNUT_TEST = {"pixel_mm": 1.0, "bin": 2, "step_deg": 30.0, "open_bins": 1}
LOTUS_TEST = {"pixel_mm": 1.0, "bin": 2, "n": 16, "full_views": 36, "view_stride": 3,
              "air_px": 2, "open_bins": 1, "reference_bin": 1, "reference_shift_mm": 0.0,
              "reference_iters": 20, "reference_tv": 1e-6}  # fmt: skip
FAST_TV = {"tv_iters": 150, "tv_cv_iters": 40, "tv_grid": (-2.0, 1.0, 1.0)}
I0 = 1000.0
FS = 10.0
N_PRE = 10
SIDE = 32


def _phantom(n: int, pixel: float, scale: float) -> torch.Tensor:
    ss = 4
    c = ((torch.arange(n * ss, dtype=torch.float64) + 0.5) / ss - 0.5 * n) * pixel
    r0, r1 = torch.meshgrid(c, c, indexing="ij")
    img = 0.05 * ((r0**2 + r1**2) <= (scale * 0.62) ** 2).double()
    img = img + 0.05 * (((r0 - 0.2 * scale) ** 2 + (r1 + 0.15 * scale) ** 2) <= (0.15 * scale) ** 2)
    return img.reshape(n, ss, n, ss).mean((1, 3))


def _scan(fod, fdd, n_px, views, step_deg, pitch, img) -> np.ndarray:
    op = FanBeamOperator(nefi.Domain.from_spacing(img.shape, pitch * fod / fdd),
                         angles_deg=[-step_deg * k for k in range(views)], fod=fod, fdd=fdd,
                         n_det=n_px, det_pitch=pitch)  # fmt: skip
    with torch.no_grad():
        return op({"mu": img}).T.numpy()


@pytest.fixture(scope="module")
def walnut():
    c = {**T.REAL_CT["walnut"], **WALNUT_TEST}
    pixel = c["pixel_mm"] * c["fod"] / c["fdd"]
    mu = _phantom(32, pixel, 0.5 * 32 * pixel)
    line = _scan(c["fod"], c["fdd"], 32, 12, 30.0, c["pixel_mm"], mu)
    raw = I0 * np.exp(-line) + np.random.default_rng(0).normal(0.0, 1.0, line.shape)
    b = T.walnut_task_from_arrays(raw, 5000.0 + 1e5 * mu.numpy(), 0, "default",
                                  overrides=WALNUT_TEST)  # fmt: skip
    return b, mu.reshape(16, 2, 16, 2).mean((1, 3))


@pytest.fixture(scope="module")
def lotus():
    c = {**T.REAL_CT["lotus"], **LOTUS_TEST}
    pixel = c["pixel_mm"] * c["fod"] / c["fdd"]
    mu = _phantom(32, pixel, 0.5 * 32 * pixel) * 0.5
    line = _scan(c["fod"], c["fdd"], 32, 36, 10.0, c["pixel_mm"], mu)
    sino = line + 0.05 + np.random.default_rng(1).normal(0.0, 0.002, line.shape)
    return T.lotus_task_from_arrays(sino, 0, "default", overrides=LOTUS_TEST)


def _recording(n_post: int = 400, seed: int = 0):
    """Raw counts at FS frames per second: ambient 7800, a flash between frames N_PRE - 1 and
    N_PRE (0.1 s before the first post-flash frame), semi-infinite cooling ``t^-1/2`` of the
    sound plate and, over a square defect, the echo of a back wall ``1 + 2 exp(-4 s / t)``."""
    rng = np.random.default_rng(seed)
    t = (np.arange(N_PRE + n_post) - (N_PRE - 1)) / FS  # seconds after the flash
    tt = np.maximum(t, 1.0 / FS)
    sound = np.where(t > 0, 790.0 / np.sqrt(tt), 0.0)
    echo = np.where(t > 0, sound * (1.0 + 2.0 * np.exp(-4.0 / tt)), 0.0)
    mask = np.zeros((SIDE, SIDE), dtype=bool)
    mask[8:16, 8:16] = True
    frames = 7800.0 + rng.normal(0.0, 4.0, (N_PRE + n_post, SIDE, SIDE))
    frames += np.where(mask[None], echo[:, None, None], sound[:, None, None])
    return frames.astype(np.float32), mask


@pytest.fixture(scope="module")
def plate():
    """The thermography task at the default frame times (12 frames up to 36 s), 8 x 8 pixels."""
    frames, mask = _recording()
    return T.pvc_task_from_frames(frames, FS, mask, 0, "default", sequence="synthetic",
                                  overrides={"crop": (0, 0, SIDE), "bin": 4})  # fmt: skip


@pytest.fixture
def fast_tv(monkeypatch):
    for k, v in FAST_TV.items():
        monkeypatch.setitem(H.HUMAN_CT, k, v)


def _inprocess_run(model_source, task_dir, workdir, timeout=900.0, *, model_id="model", seed=0,
                   device="auto", holdout=True, budget=None, figures=True, limits=None,
                   python=None, env=None):  # fmt: skip
    from nefi.scientist.runner import run_job
    from nefi.scientist.sandbox import EVIDENCE_FILE, JOB_FILE, MODEL_FILE, Job, SandboxResult

    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / MODEL_FILE).write_text(model_source)
    job = Job(model_id=model_id, task_dir=str(Path(task_dir).resolve()), seed=int(seed),
              device="cpu", holdout=holdout, budget=budget, figures=False)  # fmt: skip
    (workdir / JOB_FILE).write_text(json.dumps(job.to_dict()))
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        packet = run_job(workdir, job)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    (workdir / EVIDENCE_FILE).write_text(packet.to_json())
    return SandboxResult(workdir=workdir, model_id=model_id, returncode=0, timed_out=False,
                         seconds=0.0, evidence=packet.to_dict())  # fmt: skip


@pytest.fixture
def inprocess_sandbox(monkeypatch):
    import nefi.scientist.sandbox as sandbox_mod

    monkeypatch.setattr(sandbox_mod, "run", _inprocess_run)


# =============================================================================================
# registry and building blocks
# =============================================================================================
def test_registry_definitions_and_families():
    assert H.human_baselines_for("real_walnut_ct") == ("fbp", "tikhonov", "tv_nominal")
    assert H.human_baselines_for("real_pvc_thermography") == ("nefty_app_h", "ppt", "tsr")
    assert H.human_baselines_for("camera_blur") == ()
    for b in H.HUMAN_BASELINES.values():
        assert b.definition and b.citation and b.kind in ("model", "direct")
    rows = H.definitions_table()
    assert {r["condition"] for r in rows} == set(H.HUMAN_BASELINES)


def test_angular_weights_cg_and_tv_solvers():
    w = H.angular_weights(np.deg2rad([0.0, -30.0, -90.0, -180.0, -270.0]))
    assert w.sum() == pytest.approx(2.0 * math.pi)
    assert w[1] == pytest.approx(math.radians(45.0)) and w[3] == pytest.approx(math.pi / 2)
    even = H.angular_weights(np.deg2rad(np.arange(0.0, 360.0, 30.0)))
    np.testing.assert_allclose(even, 2.0 * math.pi / 12)
    # CG on (AᵀA + αI) x = Aᵀ m with an explicit matrix in operator form
    g = torch.Generator().manual_seed(0)
    a = torch.randn(30, 16, generator=g)

    class Mat:
        def __call__(self, fields):
            return a @ fields["mu"].reshape(-1)

        def adjoint(self, m):
            return (a.T @ m).reshape(4, 4)

    m = torch.randn(30, generator=g)
    x, its, rel = H.cg_tikhonov(Mat(), m, 0.5, maxit=50, tol=1e-6)
    exact = torch.linalg.solve(a.T @ a + 0.5 * torch.eye(16), a.T @ m)
    assert torch.allclose(x.reshape(-1), exact, atol=1e-4) and rel <= 1e-6 and its < 50
    _, its2, rel2 = H.cg_tikhonov(Mat(), m, 0.5, maxit=3, tol=1e-6)  # MATLAB pcg: maxit caps
    assert its2 == 3 and rel2 > 1e-6
    # gradient / divergence are adjoint: <∇x, q> = <x, −div q>
    x0, q = torch.randn(5, 6, generator=g), torch.randn(2, 5, 6, generator=g)
    lhs = float((H._grad(x0) * q).sum())
    assert lhs == pytest.approx(-float((x0 * H._div(q)).sum()), rel=1e-6)


def test_tsr_takes_explicit_times():
    t = np.array([1.1, 2.1, 4.1, 5.1, 7.1, 9.1, 12.1])
    frames = torch.as_tensor(np.stack([np.full((2, 2), 100.0 / np.sqrt(tt)) for tt in t]))
    res = tsr(frames, 1.0, 1e-7, order=3, times=t)
    assert res["depth"].shape == (2, 2) and torch.isfinite(res["depth"]).all()
    with pytest.raises(ValueError, match="increasing"):
        tsr(frames, 1.0, 1e-7, times=t[::-1])


# =============================================================================================
# CT methods
# =============================================================================================
def test_ct_setup_log_transform_and_fbp(walnut, lotus):
    b, truth = walnut
    task = b.to_task()
    setup = H.ct_setup(task, "cpu")
    assert setup.fit_views == [v for v in range(12) if v not in (3, 9)]
    fit = task.fit_mask()
    assert setup.i0 == pytest.approx(float(task.data.y[fit].max()))
    m = torch.log(setup.i0 / task.data.y.double())
    assert torch.allclose(setup.m, m)
    mu = H.ct_fbp(setup, setup.fit_views).double().cpu()
    corr = float(torch.corrcoef(torch.stack([mu.ravel(), truth.ravel()]))[0, 1])
    assert corr > 0.9, corr
    lsetup = H.ct_setup(lotus.to_task(), "cpu")
    assert lsetup.i0 is None and torch.allclose(lsetup.m, lotus.y.double())


@pytest.mark.parametrize("name", ["fbp", "tikhonov", "tv_nominal"])
def test_ct_baselines_are_scored_like_models(name, walnut, tmp_path, fast_tv):
    b, _ = walnut
    task = b.to_task()
    packet = H.run_human_baseline(name, task, tmp_path / name, device="cpu")
    exp = tmp_path / name / "experiment"
    assert packet.ok and packet.holdout_kind == "slices" and packet.slice_axis == 0
    assert (tmp_path / name / "task" / "task.yaml").is_file()
    assert not (tmp_path / name / "task" / "hidden.yaml").exists()
    method = json.loads((exp / H.METHOD_FILE).read_text())
    assert method["condition"] == name and method["values"]["fitted_views"] == 10
    res = evaluate(task, exp)
    assert res["ok"] and res["mechanism"] == "real" and math.isfinite(res["psnr"])
    assert res["predictive_chi"] == pytest.approx(packet.chi_holdout, rel=1e-9)
    assert res["holdout_kind"] == "slices" and res["method"]["condition"] == name
    assert res["psnr"] > 10.0, res["psnr"]
    if name == "tikhonov":
        assert method["values"]["alpha"] == 10.0 and 1 <= method["values"]["cg_iterations"] <= 20
    if name == "tv_nominal":
        assert method["values"]["lambda"] > 0 and len(method["values"]["cv_path"]) == 4
        assert method["values"]["cv_validation_views"] == [2, 8]  # fitted views 0-2, 4-8, 10, 11
    # stored results are reused
    again = H.run_human_baseline(name, task, tmp_path / name, device="cpu")
    assert again.chi_holdout == packet.chi_holdout


def test_lotus_projections_are_used_as_exported(lotus, tmp_path, fast_tv):
    task = lotus.to_task()
    packet = H.run_human_baseline("fbp", task, tmp_path / "fbp", device="cpu")
    with np.load(tmp_path / "fbp" / "experiment" / "recon.npz") as z:
        assert z["prediction"].shape == tuple(lotus.y.shape)
        assert float(np.median(np.abs(z["prediction"]))) < 1.0  # line integrals, not readings
    assert packet.ok and math.isfinite(packet.chi_holdout)


# =============================================================================================
# thermography methods
# =============================================================================================
@pytest.mark.parametrize("name", ["ppt", "tsr"])
def test_thermography_methods_find_the_defect(name, plate, tmp_path):
    task = plate.to_task()
    assert task.holdout.describe(tuple(task.data.y.shape)).startswith("whole slices")
    packet = H.run_human_baseline(name, task, tmp_path / name)
    assert packet.ok and packet.chi_holdout is None and packet.chi_fit is None
    res = evaluate(task, tmp_path / name / "experiment")
    assert res["ok"] and res["predictive_chi"] is None and res["mechanism"] == "real"
    assert res["defects_total"] == 1 and 0.0 <= res["iou_2d"] <= 1.0
    with np.load(tmp_path / name / "experiment" / "recon.npz") as z:
        mask = z["mask_2d"]
        # the volume projects back to exactly the method's own mask (App. H.3 rule)
        from nefi.instances.thermal_tomography.projection import defect_mask_2d

        assert (defect_mask_2d(torch.as_tensor(z["field"]).double()).numpy() == mask).all()
    assert res["defects_detected"] == 1, res
    method = json.loads((tmp_path / name / "experiment" / H.METHOD_FILE).read_text())
    assert method["values"]["fitted_frames"] == 9
    if name == "tsr":
        assert 7700.0 < method["values"]["ambient_counts"] < 7900.0


def test_ambient_from_the_semi_infinite_law():
    t = np.array([0.1, 1.1, 3.1, 4.1, 6.1, 11.1, 15.1, 20.1])
    frames = 7800.0 + 2500.0 / np.sqrt(t)[:, None, None] * np.ones((1, 3, 3))
    assert H.semi_infinite_ambient(frames, t, 15.0) == pytest.approx(7800.0, abs=1e-6)
    even, tu = H.resample_frames(frames, t - 0.1, 1.0)
    assert tu[0] == 0.0 and tu[-1] == 20.0 and even.shape == (21, 3, 3)


def test_app_h_model_runs_through_the_runner(plate, tmp_path, inprocess_sandbox):
    frames, mask = _recording(n_post=60)
    tiny = T.pvc_task_from_frames(frames, FS, mask, 0, "tiny", sequence="synthetic",
                                  overrides={"crop": (0, 0, SIDE), "bin": 4})  # fmt: skip
    task = tiny.to_task()
    packet = H.run_human_baseline("nefty_app_h", task, tmp_path / "apph", budget=6)
    assert packet.ok and packet.model_id == "nefty_app_h" and packet.holdout_kind == "slices"
    src = (tmp_path / "apph" / "experiment" / "model.py").read_text()
    assert src == H.human_source("nefty_app_h", task)
    res = evaluate(task, tmp_path / "apph" / "experiment", source=src)
    assert res["ok"] and math.isfinite(res["predictive_chi"]) and 0.0 <= res["iou_2d"] <= 1.0


# =============================================================================================
# the campaign
# =============================================================================================
def test_conditions_rounds_and_grid():
    assert C.condition_settings("scientist")["max_rounds"] == 6
    assert C.condition_settings("scientist", real=True)["max_rounds"] == 12
    assert C.condition_settings("real_scientist")["max_rounds"] == 12
    assert C.condition_settings("real_scientist", 3, real=True, real_max_rounds=5) == {
        "max_rounds": 12, "evidence": "full", "images": True, "flags": []}  # fmt: skip
    assert C.condition_settings("one_shot", real=True)["max_rounds"] == 1
    assert C.condition_settings("misfit_only", 4, real=True, real_max_rounds=8)["max_rounds"] == 8
    assert C.fixed_conditions_for("real_pvc_thermography") == (
        "literal", "nefty_app_h", "ppt", "tsr", "oracle")  # fmt: skip
    assert C.fixed_conditions_for("camera_blur") == ("literal", "oracle")
    runs = C.grid(["real_lotus_ct", "camera_blur"], None, ["m"], 1)
    lotus_conds = [r.condition for r in runs if r.task == "real_lotus_ct"]
    blur_conds = [r.condition for r in runs if r.task == "camera_blur"]
    assert lotus_conds[:5] == ["literal", "fbp", "tikhonov", "tv_nominal", "oracle"]
    assert blur_conds[:2] == ["literal", "oracle"] and "fbp" not in blur_conds
    assert all(r.driver == "fixed" for r in runs if r.condition in C.HUMAN_CONDITIONS)
    only = C.grid(["camera_blur"], ["literal", "ppt"], ["m"], 1)
    assert [r.condition for r in only] == ["literal"]  # a human baseline applies to its family
    assert next(r for r in runs if r.condition == "fbp").rel_dir() == Path(
        "microct_lotus/fbp/seed0"
    )
    d = commands.builtin_defaults()
    assert d["real_max_rounds"] == 12 and "tv_nominal" in d["conditions"]
    assert commands._rounds(None, d) == (6, 12) and commands._rounds(4, d) == (4, 4)


def _fake_real_rows():
    rows = []
    for seed in range(2):
        for cond, psnr, chi in (("literal", 6.5, 8.4), ("fbp", 18.0, 3.0),
                                ("tv_nominal", 22.0, 2.0), ("oracle", 25.0, 1.2)):  # fmt: skip
            rows.append({"task": "real_walnut_ct", "public_task": "microct_walnut",
                         "condition": cond, "driver": "fixed", "seed": seed, "psnr": psnr + seed,
                         "ssim": 0.5, "predictive_chi": chi, "mechanism": "real",
                         "active_seconds": 10.0})  # fmt: skip
        rows.append({"task": "real_pvc_thermography", "public_task": "flash_thermography_plate",
                     "condition": "ppt", "driver": "fixed", "seed": seed, "iou_2d": 0.3,
                     "dice_2d": 0.45, "defects_detected": 6, "defects_total": 10,
                     "mechanism": "real", "active_seconds": 0.2})  # fmt: skip
        rows.append({"task": "real_walnut_ct", "public_task": "microct_walnut",
                     "condition": "scientist", "driver": "external", "agent_model": "agent",
                     "seed": seed, "psnr": 24.0, "predictive_chi": 1.1, "mechanism": "real",
                     "rounds": 7})  # fmt: skip
    return rows


def test_report_has_the_human_baselines_table(tmp_path):
    rows = _fake_real_rows()
    text = C.results_tables(rows)
    assert "### Real instrument data" in text and "### Human baselines" in text
    assert "| real_walnut_ct | reference |" in text and "| expert |" not in text
    human = text.split("### Human baselines")[1]
    assert "| real_walnut_ct | fbp | 2 | 18.5 ±" in human
    assert "scientist" not in human.split("- `")[0]  # agents stay out of the baseline table
    assert "- `tv_nominal` — non-negative TV-regularized" in human
    assert "Kak & Slaney 1988" in human and "- `reference` — the hand-built" in human
    assert "| flash_thermography_plate" not in human and "| real_pvc_thermography | ppt |" in human
    assert "predictive χ ↓" in text
    (tmp_path / C.RESULTS_CSV).write_text(C.rows_to_csv(rows))
    back = C.read_results_csv(tmp_path / C.RESULTS_CSV)
    assert back[0]["predictive_chi"] == pytest.approx(8.4)
    md = C.report(tmp_path)
    assert "### Human baselines" in md


def test_campaign_runs_the_human_baselines(walnut, tmp_path, monkeypatch, fast_tv,
                                           inprocess_sandbox):  # fmt: skip
    b, _ = walnut
    monkeypatch.setitem(T._REGISTRY, "real_walnut_ct", lambda seed, size: b)
    conds = ["literal", "fbp", "tikhonov", "tv_nominal", "oracle"]
    out = C.run_campaign(["real_walnut_ct"], conds, ["m"], seeds=1, out=tmp_path, size="default",
                         budget=40, device="cpu")  # fmt: skip
    rows = C.read_results_csv(out / C.RESULTS_CSV)
    assert {r["condition"] for r in rows} == set(conds)
    assert all(r["ok"] and r["driver"] == "fixed" for r in rows)
    assert all(r["holdout_kind"] == "slices" for r in rows)
    assert all(math.isfinite(r["predictive_chi"]) for r in rows)
    md = (out / C.REPORT_FILE).read_text()
    assert "### Human baselines" in md and "| real_walnut_ct | reference |" in md
    # prepare: a real task gets 12 experiments and the real-data paragraph
    (run,) = C.prepare(["real_walnut_ct"], [0], tmp_path, size="default")
    state = json.loads((Path(run) / "session.json").read_text())
    assert state["config"]["max_rounds"] == 12
    protocol = " ".join((Path(run) / "PROTOCOL.md").read_text().split())
    assert "recording of a real instrument" in protocol and "Budget: 12 experiments" in protocol
    assert "2 of 12 (indices 3, 9;" in protocol
    man = json.loads((tmp_path / C.MANIFEST_FILE).read_text())
    assert man["fixed"][0]["conditions"] == ["literal", "fbp", "tikhonov", "tv_nominal", "oracle"]
