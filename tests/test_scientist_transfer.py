"""The transfer test: an accepted model on a second recording of the same instrument.

Tiny synthetic recordings on the CPU (seconds): per-scan flags and frozen parameters, the
projector re-aimed at new angles, the prediction-only mode on a fan-beam scan with views the
task never used (through the sandboxed prediction step), a re-inversion that keeps the
instrument parameters and refits a per-scan one, the result tables and the campaign hook. The
recorded second recordings are only read by the ``slow`` tests, which skip without the data.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import nefi
from nefi.physics.fanbeam import FanBeamOperator
from nefi.scientist.bench import campaign as C
from nefi.scientist.bench import commands
from nefi.scientist.bench import facts as F
from nefi.scientist.bench import human as H
from nefi.scientist.bench import tasks as T
from nefi.scientist.bench import transfer as TR
from nefi.scientist.model_spec import NuisanceForward, check_source, load_module, validate
from nefi.scientist.task import HiddenTruth, HoldoutSpec, Task, TaskData

WALNUT_TEST = {"pixel_mm": 1.0, "bin": 2, "step_deg": 30.0, "open_bins": 1}
LOTUS_TEST = {"pixel_mm": 1.0, "bin": 2, "n": 16, "full_views": 36, "view_stride": 3,
              "air_px": 2, "open_bins": 1, "reference_bin": 1, "reference_shift_mm": 0.0,
              "reference_iters": 20, "reference_tv": 1e-6}  # fmt: skip

FLAGGED = '''"""A camera: blur of unknown width, a gain and an offset that changes per recording."""
import torch

PARAMS = {
    "sigma": {"init": 1.5, "min": 0.5, "max": 4.0, "log": True},
    "offset": {"init": 0.0, "min": -1.0, "max": 1.0, "per_scan": True},
    "gain": {"min": 0.5, "max": 2.0},
}
PRIOR = "nonnegative"
WARM_START = "v3"


def forward(x, p):
    return p["gain"] * x + p["offset"] + 0.0 * p["sigma"]
'''

BLUR = '''"""Separable Gaussian blur (instrument) and an offset (per recording)."""
import torch

PARAMS = {
    "sigma": {"init": 1.0, "min": 0.3, "max": 4.0, "log": True},
    "offset": {"init": 0.0, "min": -1.0, "max": 1.0, "per_scan": True},
}
PRIOR = "nonnegative"
NOISE = "auto"
REPRESENTATION = "neural"


def forward(x, p):
    r = torch.arange(-6, 7, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (r / p["sigma"]) ** 2)
    k = k / k.sum()
    y = torch.nn.functional.conv2d(x[None, None], k.view(1, 1, -1, 1), padding=(6, 0))
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1), padding=(0, 6))
    return y[0, 0] + p["offset"]
'''

PROJECTORS = '''"""Three projectors built three ways."""
import torch

import nefi
from nefi.physics.fanbeam import FanBeamOperator as FB

DOM = nefi.Domain.from_spacing((8, 8), 1.0)
A = nefi.physics.fanbeam.FanBeamOperator(
    DOM, angles_deg=[-30.0 * k for k in range(12)], fod=50.0, fdd=100.0, n_det=12, det_pitch=2.0
)
ANG = [0.1 * k for k in range(12)]
B = FB(DOM, ANG, 50.0, 100.0, 12, 2.0)
C = FB(DOM, angles=ANG, fod=50.0, fdd=100.0, n_det=12, det_pitch=2.0)
PARAMS = {}


def forward(x, p):
    return A({"mu": x}) + B({"mu": x}) + C({"mu": x})
'''


# =============================================================================================
# synthetic recordings
# =============================================================================================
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
def walnut_pair():
    """A walnut-like task (12 views at 30°) and its second recording: views 1, 4, ... of a
    36-view scan of the same object with another tube-output drift."""
    c = {**T.REAL_CT["walnut"], **WALNUT_TEST}
    pixel = c["pixel_mm"] * c["fod"] / c["fdd"]
    mu = _phantom(32, pixel, 0.5 * 32 * pixel)
    line = _scan(c["fod"], c["fdd"], 32, 36, 10.0, c["pixel_mm"], mu)  # (32 px, 36 views)
    rng = np.random.default_rng(0)
    drift = 1.0 + 0.05 * np.sin(np.arange(36) / 5.0)
    dense = 1000.0 * drift[None, :] * np.exp(-line) + rng.normal(0.0, 1.0, line.shape)
    reference = 5000.0 + 1e5 * mu.numpy()
    first = T.walnut_task_from_arrays(
        1000.0 * np.exp(-line[:, 0::3]) + rng.normal(0.0, 1.0, (32, 12)),
        reference,
        0,
        "default",
        overrides=WALNUT_TEST,
    )
    second = T.walnut_second_recording(
        raw=dense, reference=reference, stride=3, start=1, overrides=WALNUT_TEST
    )
    return first, second, mu


@pytest.fixture(scope="module")
def lotus_scan():
    c = {**T.REAL_CT["lotus"], **LOTUS_TEST}
    pixel = c["pixel_mm"] * c["fod"] / c["fdd"]
    mu = _phantom(32, pixel, 0.5 * 32 * pixel) * 0.5
    line = _scan(c["fod"], c["fdd"], 32, 36, 10.0, c["pixel_mm"], mu)
    sino = line + 0.05 + np.random.default_rng(1).normal(0.0, 0.002, line.shape)
    b = T.lotus_task_from_arrays(sino, 0, "default", overrides=LOTUS_TEST)
    views = T.lotus_unused_views(sino, overrides=LOTUS_TEST)
    return b, views, mu.reshape(16, 2, 16, 2).mean((1, 3))


def _camera_task(seed: int, offset: float, n: int = 16) -> Task:
    """A blurred binary pattern plus an offset (σ = 1.5 px), noise 0.01, with its truth."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, n))
    r, c = rng.integers(2, n // 2, size=2)
    x[r : r + 6, c : c + 5] = 1.0
    x[n - 5 : n - 2, 2 : n - 3] = 1.0
    truth = TR.freeze_params(BLUR, {}, "all")[0]  # the same file without the per_scan flags
    spec = validate(truth)
    fwd = NuisanceForward(load_module(truth, filename="model_truth.py").forward, spec.params)
    with torch.no_grad():
        y = fwd(torch.as_tensor(x, dtype=torch.float32), {"sigma": 1.5, "offset": offset})
    y = y.double().numpy() + rng.normal(0.0, 0.01, (n, n))
    return Task(
        name="camera",
        brief="A camera.",
        shape=(n, n),
        data=TaskData(torch.as_tensor(y), noise_std=0.01),
        holdout=HoldoutSpec(kind="random", fraction=0.1, seed=seed),
        budget=150,
        hidden=HiddenTruth(gt=torch.as_tensor(x), rubric={}),
    )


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
# the model file: flags, frozen parameters, angles
# =============================================================================================
def test_per_scan_flags_and_frozen_parameters():
    assert TR.per_scan_names(FLAGGED) == ["offset"]
    fitted = {"sigma": 1.8, "offset": 0.2, "gain": 1.3}
    src, rec = TR.freeze_params(FLAGGED, fitted)
    assert rec["per_scan"] == ["offset"] and rec["free"] == {"offset": 0.2}
    assert rec["frozen"] == {"sigma": 1.8, "gain": 1.3} and rec["missing"] == []
    assert "per_scan" not in src and src.split("def forward")[1] == FLAGGED.split("def forward")[1]
    spec = validate(src)  # the frozen file follows the model-file contract
    s, g, o = spec.params["sigma"], spec.params["gain"], spec.params["offset"]
    assert s.log and s.init == pytest.approx(1.8) and s.max / s.min - 1.0 < 1e-5
    assert g.init == pytest.approx(1.3) and g.max - g.min == pytest.approx(2e-6 * 1.5, rel=1e-3)
    assert (o.min, o.max, o.init) == (-1.0, 1.0, pytest.approx(0.2))
    # whatever the optimizer does to the raw values, the frozen ones stay put
    fwd = NuisanceForward(lambda x, p: x, spec.params)
    with torch.no_grad():
        for raw in fwd.raw.values():
            raw.fill_(12.0)
    est = fwd.estimates()
    assert est["sigma"] == pytest.approx(1.8, rel=1e-5) and est["gain"] == pytest.approx(
        1.3, rel=1e-5
    )
    assert est["offset"] > 0.99  # the per-scan parameter is free in its bracket
    # explicit lists replace the flags; "all" frees everything; missing fits keep init
    _, rec2 = TR.freeze_params(FLAGGED, fitted, ["gain", "nope"])
    assert rec2["per_scan"] == ["gain"] and "offset" in rec2["frozen"]
    assert rec2["unknown_per_scan"] == ["nope"]
    assert set(TR.freeze_params(FLAGGED, fitted, "all")[1]["free"]) == {"sigma", "offset", "gain"}
    _, rec3 = TR.freeze_params(FLAGGED, {})
    assert rec3["missing"] == ["sigma", "offset", "gain"]
    assert rec3["frozen"]["gain"] == pytest.approx(1.25)  # the midpoint init
    # the transfer source also drops a warm start, which names an experiment of the task
    out, rec4 = TR.transfer_source(FLAGGED, fitted)
    assert rec4["dropped"] == ["WARM_START"] and "WARM_START =" not in out
    assert validate(out).params["sigma"].init == pytest.approx(1.8)
    with pytest.raises(TR.TransferError, match="FanBeamOperator"):
        TR.transfer_source(FLAGGED, fitted, angles_deg=[0.0, 30.0])


def test_the_projector_is_aimed_at_new_angles():
    new = [-15.0 - 30.0 * k for k in range(12)]
    src, n = TR.set_fanbeam_angles(PROJECTORS, new)
    assert n == 3 and check_source(src)[1] == []
    mod = load_module(src, filename="model_aimed.py")
    for op in (mod.A, mod.B, mod.C):
        np.testing.assert_allclose(op.angles.numpy(), np.radians(new), atol=1e-12)
    assert mod.ANG == [0.1 * k for k in range(12)]  # only the constructor arguments change
    same, n2 = TR.set_fanbeam_angles(src, new)
    assert n2 == 3 and load_module(same, filename="model_again.py").A.angles.numel() == 12
    assert TR.set_fanbeam_angles(BLUR, new) == (BLUR, 0)


def test_walnut_second_recording_from_a_dense_scan(walnut_pair):
    first, second, _ = walnut_pair
    assert tuple(second.y.shape) == tuple(first.y.shape) == (12, 16)
    np.testing.assert_allclose(second.known["angles_deg"], [-(10.0 + 30.0 * k) for k in range(12)])
    assert first.known["angles_deg"][:2] == [0.0, -30.0]
    assert "36-projection scan" in second.meta["recording"]
    assert second.holdout == first.holdout and second.shape == first.shape
    from nefi.scientist import data_context

    for src in (second.literal_source, second.oracle_source):
        with data_context.recording(second.y):
            mod = load_module(src, filename="model_second.py")
        op = mod.FANBEAM
        np.testing.assert_allclose(np.degrees(op.angles.numpy()), second.known["angles_deg"])
    # the reference reads the open-beam level of this scan's projections off its outer bins
    # (data_stat on the recording it runs on: the same file follows either scan)
    y = second.y.double().numpy()
    i0 = mod.I0_PER_VIEW.double().numpy()
    np.testing.assert_allclose(i0, 0.5 * (y[:, 0] + y[:, -1]), rtol=1e-5)
    tail = [s.oracle_source.split("N = ")[1].split("I0_PER_VIEW")[1] for s in (first, second)]
    assert tail[0] == tail[1]
    # the task's own sources are unchanged: the angle expression of the brief
    assert "angles_deg=[-30.0 * k for k in range(12)]" in first.oracle_source
    assert "angles_deg=[-10.0 - 30.0 * k for k in range(12)]" in second.oracle_source


# =============================================================================================
# predict: views of the same scan that the task never used
# =============================================================================================
def test_prediction_only_on_a_fan_beam_scan(lotus_scan, tmp_path):
    b, views, truth = lotus_scan
    task = b.to_task()
    assert views["data"].shape == (2, 12, 16) and views["views"][0][:2] == [1, 4]
    np.testing.assert_allclose(views["angles_deg"][1][:2], [-20.0, -50.0])
    params = {"det_shift_mm": 0.0, "air_offset": 0.05, "bh": 0.0}
    res = TR.transfer_test("real_lotus_ct", b.oracle_source, params, tmp_path / "ref", "predict",
                           field=truth, task=task, recording=views, device="cpu")  # fmt: skip
    assert res["ok"], res
    assert (
        res["mode"] == "predict" and res["n_views"] == 24 and len(res["transfer_chi_batches"]) == 2
    )
    with np.load(tmp_path / "ref" / "prediction.npz") as z:
        assert z["prediction"].shape == (2, 12, 16)
    aimed = (tmp_path / "ref" / "predict" / "model_b1.py").read_text()
    assert "-20," in aimed and "-50," in aimed  # the second batch: 2 views after the task's
    zero = TR.transfer_test("real_lotus_ct", b.oracle_source, params, tmp_path / "zero",
                            "predict", field=torch.zeros(16, 16), task=task, recording=views,
                            device="cpu")  # fmt: skip
    assert zero["ok"] and res["transfer_chi"] < 0.2 * zero["transfer_chi"]
    stored = json.loads((tmp_path / "ref" / TR.TRANSFER_FILE).read_text())
    assert stored["transfer_chi"] == pytest.approx(res["transfer_chi"])
    # a direct method's reconstruction is projected at the new angles with the nominal projector
    H.run_human_baseline("fbp", task, tmp_path / "fbp", device="cpu")
    recon = tmp_path / "fbp" / "experiment" / "recon.npz"
    fbp = TR.transfer_test("real_lotus_ct", None, {}, tmp_path / "fbp_t", "predict", field=recon,
                           method="fbp", task=task, recording=views, device="cpu")  # fmt: skip
    assert fbp["ok"] and math.isfinite(fbp["transfer_chi"])
    # a model without a projector to re-aim fails cleanly, as a result
    bad = TR.transfer_test("real_lotus_ct", BLUR, {}, tmp_path / "bad", "predict", field=truth,
                           task=task, recording=views, device="cpu")  # fmt: skip
    assert not bad["ok"] and "FanBeamOperator" in bad["error"]


# =============================================================================================
# reinvert: the instrument parameters stay, the per-scan ones are fitted again
# =============================================================================================
def test_reinversion_freezes_the_instrument(tmp_path, inprocess_sandbox):
    second = _camera_task(1, offset=0.3)
    fitted = {"sigma": 1.5, "offset": 0.1}
    res = TR.transfer_test("camera", BLUR, fitted, tmp_path / "t", "reinvert", recording=second,
                           device="cpu")  # fmt: skip
    assert res["ok"], res
    assert res["per_scan"] == ["offset"] and res["frozen"] == {"sigma": 1.5}
    assert res["params"]["sigma"] == pytest.approx(1.5, rel=1e-5)
    assert abs(res["params"]["offset"] - 0.1) > 1e-3 and res["refitted"]["offset"] is not None
    assert math.isfinite(res["transfer_chi"]) and math.isfinite(res["transfer_psnr"])
    src = (tmp_path / "t" / "experiment" / "model.py").read_text()
    assert "frozen at the value fitted" in src and "per_scan" not in src
    assert not (tmp_path / "t" / "task" / "hidden.yaml").exists()  # the public part only
    # every parameter free: a refit on the second recording
    refit = TR.transfer_test("camera", BLUR, fitted, tmp_path / "r", "reinvert", per_scan="all",
                             recording=second, device="cpu")  # fmt: skip
    assert refit["ok"] and refit["frozen"] == {} and set(refit["per_scan"]) == {"sigma", "offset"}


# =============================================================================================
# report and campaign
# =============================================================================================
def _rows():
    rows = []
    for seed in range(2):
        base = {"seed": seed, "mechanism": "real", "driver": "fixed"}
        for cond, chi, tchi in (("literal", 8.0, 9.0), ("oracle", 1.2, 1.5)):
            rows.append(
                base
                | {"task": "real_walnut_ct", "condition": cond, "predictive_chi": chi}
                | {"transfer_mode": "reinvert", "transfer_chi": tchi + 0.1 * seed}
                | {"transfer_psnr": 24.0, "transfer_ssim": 0.9, "transfer_per_scan": ""}
            )
        rows.append(
            base
            | {"task": "real_pvc_thermography", "condition": "oracle", "predictive_chi": 1.4}
            | {"transfer_mode": "reinvert", "transfer_chi": 1.6, "transfer_iou": 0.3}
            | {"transfer_dice": 0.45, "transfer_defects_detected": 9, "transfer_defects_total": 15}
            | {"transfer_per_scan": "flash_delay_s;gain;offset"}
        )
        rows.append(
            base
            | {"task": "real_lotus_ct", "condition": "scientist", "driver": "external"}
            | {"agent_model": "agent", "predictive_chi": 3.0, "transfer_mode": "predict"}
            | {"transfer_chi": 3.3, "transfer_error": "boom" if seed else None}
        )
    return rows


def test_transfer_table_columns_and_merge(tmp_path):
    rows = _rows()
    text = C.transfer_table(rows)
    assert text.startswith("### Transfer to a second recording")
    assert "| real_walnut_ct | reference | — | 2 | reinvert | 1.2 ± 0 |" in text
    assert "flash_delay_s, gain, offset" in text and "9 ± 0 / 15" in text
    assert "| real_lotus_ct | scientist | external: agent | 2 | predict |" in text
    assert "1 / 2 |" in text  # one failed transfer
    assert "- `real_lotus_ct` (predict):" in text
    assert "### Transfer to a second recording" in C.results_tables(rows)
    assert C.transfer_table([{"task": "real_walnut_ct", "mechanism": "real"}]) == ""
    csv_text = C.rows_to_csv(rows)
    assert "transfer_chi" in csv_text.splitlines()[0] and "transfer_iou" in csv_text.splitlines()[0]
    (tmp_path / C.RESULTS_CSV).write_text(csv_text)
    back = C.read_results_csv(tmp_path / C.RESULTS_CSV)
    assert back[0]["transfer_chi"] == pytest.approx(9.0) and back[0]["transfer_mode"] == "reinvert"
    assert back[2]["transfer_defects_detected"] == 9
    # a run's transfer.json joins its row
    run = tmp_path / "camp" / "microct_walnut" / "oracle" / "seed0"
    (run / TR.TRANSFER_DIR).mkdir(parents=True)
    first_row = rows[1] | {"run_dir": "microct_walnut/oracle/seed0", "transfer_chi": None}
    (run / "result.json").write_text(json.dumps(first_row | {"transfer_mode": None}))
    stored = {"version": TR.TRANSFER_VERSION, "mode": "reinvert", "transfer_chi": 1.7}
    stored |= {"per_scan": ["a", "b"], "recording": "the second scan", "error": None}
    (run / TR.TRANSFER_DIR / TR.TRANSFER_FILE).write_text(json.dumps(stored))
    (loaded,) = C.load_results(tmp_path / "camp")
    assert loaded["transfer_chi"] == 1.7 and loaded["transfer_per_scan"] == "a;b"
    assert TR.transfer_fresh(run)
    md = C.report(tmp_path / "camp")
    assert "### Transfer to a second recording" in md and "the second scan" in md


def test_collect_transfers_every_run(walnut_pair, tmp_path, monkeypatch, inprocess_sandbox):
    first, second, _ = walnut_pair
    monkeypatch.setitem(T._REGISTRY, "real_walnut_ct", lambda seed, size: first)
    spec = dataclasses.replace(TR.SECOND_RECORDINGS["real_walnut_ct"], build=lambda s, z: second)
    monkeypatch.setitem(TR.SECOND_RECORDINGS, "real_walnut_ct", spec)
    conds = ["literal", "fbp", "oracle"]
    out = C.run_campaign(["real_walnut_ct"], conds, ["m"], seeds=1, out=tmp_path, budget=30,
                         device="cpu")  # fmt: skip
    md = C.collect(out, run_fixed=False, transfer=True, device="cpu")
    assert (out / "_hidden" / "real_walnut_ct" / "transfer_seed0" / "hidden.yaml").is_file()
    for cond in conds:
        t = json.loads((out / "microct_walnut" / cond / "seed0" / "transfer" / "transfer.json")
                       .read_text())  # fmt: skip
        assert t["ok"] and math.isfinite(t["transfer_chi"]) and t["condition"] == cond, t
        assert math.isfinite(t["transfer_psnr"])
    ref = json.loads((out / "microct_walnut/oracle/seed0/transfer/transfer.json").read_text())
    assert ref["per_scan"] == [] and set(ref["frozen"]) == {
        "det_shift_mm", "dark", "flat_slope", "bh", "blur_bins"}  # fmt: skip
    model = (out / "microct_walnut/oracle/seed0/transfer/experiment/model.py").read_text()
    assert model.startswith('"""Reference model') and "-10, -40," in model  # its angles
    assert "### Transfer to a second recording" in md
    rows = C.read_results_csv(out / C.RESULTS_CSV)
    assert all(math.isfinite(r["transfer_chi"]) for r in rows)
    assert C.run_transfers(out, device="cpu") == 0  # fresh results are kept
    # one run from the command line: the campaign supplies the task and the recording
    js = json.loads(commands.transfer_cmd(str(out / "microct_walnut" / "oracle" / "seed0"),
                                          per_scan="all", device="cpu"))  # fmt: skip
    assert js["ok"] and js["condition"] == "oracle" and js["frozen"] == {}


# =============================================================================================
# the facts script, building blocks
# =============================================================================================
def test_facts_building_blocks(lotus_scan):
    rng = np.random.default_rng(0)
    lev = 2000.0 * (1.0 + 0.001 * rng.standard_normal(120))
    lev[60:] *= 1.01  # a 1 % step of the tube output
    f = F.drift_facts(lev, 3.0)
    assert f["largest_step_between"] == [59, 60] and f["largest_step_pct"] == pytest.approx(
        1.0, abs=0.3
    )
    assert f["n_steps"] >= 1 and f["largest_step_angle_deg"] == pytest.approx(180.0)
    assert 0.05 < f["level_noise_pct"] < 0.2
    t = np.arange(1, 101) / 10.0
    a, d, err = F.semi_infinite_fit(t, 1000.0 / np.sqrt(t + 0.17))
    assert (
        d == pytest.approx(0.17, abs=2e-3) and a == pytest.approx(1000.0, rel=1e-2) and err < 1e-3
    )
    b, _, truth = lotus_scan
    src = F.lotus_scatter_source(b.oracle_source)
    spec = validate(src)
    assert {"scatter_frac", "scatter_width_bins", "air_offset", "bh"} <= set(spec.params)
    assert src.startswith('"""Reference model with a scatter kernel')
    assert "FANBEAM = nefi.physics.fanbeam.FanBeamOperator(" in src
    fwd = NuisanceForward(load_module(src, filename="model_scatter.py").forward, spec.params)
    with torch.no_grad():
        y = fwd(truth.float(), {"scatter_frac": 0.0})
        y0 = NuisanceForward(load_module(b.oracle_source, filename="model_ref.py").forward,
                             validate(b.oracle_source).params)(truth.float())  # fmt: skip
    assert tuple(y.shape) == tuple(b.y.shape)
    # without scatter the kernel model is the reference (same air offset and beam hardening)
    assert torch.allclose(y, y0, atol=1e-4)


# =============================================================================================
# the recorded second recordings (local data only)
# =============================================================================================
@pytest.mark.slow
@pytest.mark.skipif(
    not T.data_available("fips", "walnut", "FullSizeSinograms.mat"),
    reason="FIPS walnut files not found under $NEFI_DATA/fips/walnut",
)
def test_recorded_walnut_second_recording():
    b = T.walnut_second_recording()
    assert tuple(b.y.shape) == (120, 164) and b.shape == (164, 164)
    np.testing.assert_allclose(b.known["angles_deg"][:2], [-1.5, -4.5])
    assert 0.03 < float(b.gt.max()) < 0.07 and "1200-projection scan" in b.meta["recording"]
    rows = F.walnut_open_beam()
    assert [r["views"] for r in rows] == [120, 1200, 120]


@pytest.mark.slow
@pytest.mark.skipif(
    not T.data_available("fips", "lotus", "sinogram.mat"),
    reason="FIPS lotus files not found under $NEFI_DATA/fips/lotus",
)
def test_recorded_lotus_unused_views():
    v = T.lotus_unused_views()
    assert v["data"].shape == (2, 120, 140) and v["views"][0][:2] == [1, 4]
    np.testing.assert_allclose([v["angles_deg"][0][0], v["angles_deg"][1][0]], [-1.0, -2.0])


@pytest.mark.slow
@pytest.mark.skipif(
    not T.data_available("pvc", "irtpvc", f"{T.REAL_SECOND['pvc']['sequence']}.mat"),
    reason="PVC-Infrared second sequence not found under $NEFI_DATA/pvc/irtpvc",
)
def test_recorded_pvc_second_sequence():
    b = T.pvc_second_recording()
    assert tuple(b.y.shape) == (12, 32, 32) and b.meta["sequence"] == "Z_014"
    assert float(b.arrays["defect_mask"].sum()) > 50 and "Z_014" in b.meta["recording"]
