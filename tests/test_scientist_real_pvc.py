"""The real flash-thermography task of the hidden-physics benchmark (``real_pvc_thermography``).

Fast tests build the task from a small synthetic recording (raw counts with an ambient level, a
flash and a slowly cooling "defect"); the test on the recorded PVC-Infrared sequence is ``slow``
and skipped when ``$NEFI_DATA/pvc/irtpvc`` is absent.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from nefi.errors import ConfigError
from nefi.scientist.bench import campaign as C
from nefi.scientist.bench import tasks as T
from nefi.scientist.bench.evaluate import check_rubric, evaluate, pvc_defect_metrics
from nefi.scientist.model_spec import NuisanceForward, load_module, validate
from nefi.scientist.task import Task

FS = 10.0
N_PRE = 10
SIDE = 32  # camera pixels of the synthetic window (crop (0, 0, 32), bin 4: an 8 x 8 grid)
OVERRIDES = {"crop": (0, 0, SIDE), "bin": 4}


def synthetic_recording(n_post: int = 45, seed: int = 0):
    """Raw counts ``(frames, SIDE, SIDE)``: ambient 7800 + noise, a flash after frame
    ``N_PRE - 1`` and a square "defect" (rows / columns 8..15) that cools more slowly."""
    rng = np.random.default_rng(seed)
    n_t = N_PRE + n_post
    t = np.arange(n_t) - (N_PRE - 1)  # frame N_PRE is the first after the flash (t = 1)
    sound = np.where(t > 0, 2500.0 / np.sqrt(np.maximum(t, 1)), 0.0)
    slow = np.where(t > 0, 2500.0 / np.maximum(t, 1) ** 0.35, 0.0)
    mask = np.zeros((SIDE, SIDE), dtype=bool)
    mask[8:16, 8:16] = True
    frames = 7800.0 + rng.normal(0.0, 4.0, (n_t, SIDE, SIDE))
    frames += np.where(mask[None], slow[:, None, None], sound[:, None, None])
    return frames.astype(np.float32), mask


@pytest.fixture(scope="module")
def tiny_bundle():
    frames, mask = synthetic_recording()
    return T.pvc_task_from_frames(
        frames, FS, mask, 0, "tiny", sequence="synthetic", overrides=OVERRIDES
    )


def _predict(source: str, x: torch.Tensor, values: dict | None = None) -> torch.Tensor:
    spec = validate(source)
    mod = load_module(source, filename="model_test.py")
    with torch.no_grad():
        return NuisanceForward(mod.forward, spec.params)(x.float(), values)


def _inprocess_run(model_source, task_dir, workdir, timeout=900.0, *, model_id="model", seed=0,
                   device="auto", holdout=True, budget=None, figures=True, limits=None,
                   python=None, env=None):  # fmt: skip
    """``sandbox.run`` without the subprocess: the real runner (``run_job``) on the CPU."""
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


# =============================================================================================
# the task
# =============================================================================================
def test_real_task_is_registered_but_not_in_the_default_grid():
    assert "real_pvc_thermography" in T.task_names()
    assert "real_pvc_thermography" in T.REAL_TASK_NAMES
    assert "real_pvc_thermography" not in T.TASK_NAMES
    assert T.PUBLIC_NAMES["real_pvc_thermography"] == "flash_thermography_plate"
    assert all(t.task not in T.REAL_TASK_NAMES for t in C.grid(None, ["literal"], None, 1))


def test_data_root_needs_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("NEFI_DATA", raising=False)
    with pytest.raises(ConfigError, match="NEFI_DATA"):
        T.data_root("pvc")
    assert not T.data_available("pvc", "irtpvc")
    (tmp_path / "pvc").mkdir()
    monkeypatch.setenv("NEFI_DATA", str(tmp_path))
    assert T.data_root("pvc") == tmp_path / "pvc"
    assert not T.data_available("pvc", "irtpvc", "Z_005.mat")


def test_raw_counts_window_frames_and_mask(tiny_bundle):
    b = tiny_bundle
    frames, mask = synthetic_recording()
    times = T.REAL_PVC["tiny"]["frames_s"]
    assert b.meta["flash_frame"] == N_PRE
    assert b.meta["frame_indices"] == [N_PRE + int(10 * t) for t in times]
    n = SIDE // 4
    assert b.shape == (n, n, T.REAL_PVC["tiny"]["nz"])
    assert tuple(b.y.shape) == (len(times), n, n)
    # raw counts: binned, nothing subtracted
    ref = frames[b.meta["frame_indices"]].reshape(len(times), n, 4, n, 4).mean(axis=(2, 4))
    assert np.allclose(b.y.numpy(), ref, atol=1e-2)
    assert float(b.y.min()) > 7700.0
    assert b.noise_std is None and b.holdout == {"kind": "slices", "axis": 0, "every": 4}
    dm = b.arrays["defect_mask"].numpy()
    assert dm.shape == (n, n) and dm[2:4, 2:4].all() and dm.sum() == 4
    assert set(np.unique(b.arrays["defect_labels"].numpy())) == {0.0, 1.0}
    assert b.gt is None and b.truth_params == {}
    assert b.mechanism == "real instrument; not planted"
    assert b.rubric["real"] and b.rubric["metrics"] == "pvc_defects"
    task = b.to_task()
    assert task.name == "flash_thermography_plate"
    assert task.hidden.extra["expert_source"] == task.hidden.oracle_source
    assert task.holdout_mask().any()


def test_brief_states_the_experiment_and_hides_the_instrument_physics(tiny_bundle):
    brief = tiny_bundle.brief.lower()
    for stated in ("raw camera counts", "5 mm thick", "frames per second", "mm per camera pixel"):
        assert stated in brief, stated
    # the solver's options are listed with their call conventions ...
    for option in ("depth_grading=", "robin_h=", "front_h=", "time_offset=", "duration=",
                   "amplitude=", 'readout="surface"', "flashpulse(", "substeps"):  # fmt: skip
        assert option in brief, option
    # ... by their keywords only: nothing says the instrument needs them
    prose = brief.replace("time_offset", "").replace("duration=", "")
    for hidden in ("gain", "offset", "ambient", "emissiv", "convect", "heat loss", "blur",
                   "point-spread", "psf", "non-uniform", "duration", "dark"):  # fmt: skip
        assert hidden not in prose, hidden
    assert "real_pvc" not in brief and "thermography_plate" not in brief


def test_brief_code_runs_as_written(tiny_bundle):
    import nefi

    b = tiny_bundle
    examples = b.meta["code_examples"]
    assert len(examples) == 2  # the solver as stated, then its options
    ns = {"nefi": nefi, "torch": torch}
    for ex in examples:  # in order: the second example uses SCALES from the first
        for var, shape in ex["given"].items():  # () is a 0-d tensor
            dtype = torch.float64 if var == "T0" else torch.float32
            ns[var] = torch.rand(tuple(shape), dtype=dtype)
        *setup, call = ex["code"]
        for stmt in ex["code"]:
            assert stmt in b.brief, stmt
        for stmt in setup:
            exec(stmt, ns)
        out = eval(call, ns)
        assert tuple(out.shape) == tuple(ex["returns"]) == tuple(b.y.shape)
        assert bool(torch.isfinite(out).all())
        assert f"shape {tuple(ex['returns'])}" in b.brief


def test_reference_models_validate_and_predict_the_data_shape(tiny_bundle):
    b = tiny_bundle
    app_h = b.hidden_extra["app_h_source"]
    a = torch.full(b.shape, b.known["unitless"]["alpha_pvc"])
    uniform = b.hidden_extra["uniform_reference_source"]
    lit, exp = validate(b.literal_source), validate(b.oracle_source)
    assert not lit.params and set(validate(app_h).params) == {"gain", "offset"}
    assert {"gain", "offset", "flash_tilt_x", "flash_delay_s", "h_back_mm_s"} <= set(exp.params)
    assert {"gain", "offset", "flash_tilt_x", "offset_xy"} <= set(validate(uniform).params)
    assert len(exp.params) <= 12
    assert b.hidden_extra["reference_source"] == b.oracle_source
    for src in (b.literal_source, app_h, b.oracle_source, uniform):
        pred = _predict(src, a)
        assert tuple(pred.shape) == tuple(b.y.shape) and torch.isfinite(pred).all()
    # the references start at the recording's levels (pre-flash counts plus the first frame's rise)
    for src in (app_h, b.oracle_source, uniform):
        pred = _predict(src, a)
        assert abs(float(pred[0].mean()) - float(b.y[0].mean())) < 5.0
    assert float(_predict(b.literal_source, a).max()) <= 1.0 + 1e-5  # no conversion to counts


def test_rubric_records_mechanisms_without_a_verdict(tiny_bundle):
    b = tiny_bundle
    app_h = b.hidden_extra["app_h_source"]
    present = {
        src: [c["id"] for c in check_rubric(b.rubric, src)["structure"] if c["passed"]]
        for src in (b.literal_source, app_h, b.oracle_source)
    }
    assert present[b.literal_source] == []
    assert present[app_h] == ["offset", "gain", "back_face_loss", "lateral_zero_flux"]
    assert present[b.oracle_source] == present[app_h] + ["flash_nonuniform", "flash_timing"]
    agent = app_h.replace(
        '"offset": {', '"flash_delay": {"init": 0.0, "min": 0.0, "max": 0.3},\n    "offset": {'
    ).replace('("neumann", "neumann", "robin")', '"robin"')
    got = [c["id"] for c in check_rubric(b.rubric, agent)["structure"] if c["passed"]]
    assert "flash_timing" in got and "lateral_zero_flux" not in got  # "robin": periodic
    # zero-flux back face: robin_h is still passed, but bc= decides
    no_loss = app_h.replace('("neumann", "neumann", "robin")', '("neumann", "neumann", "neumann")')
    got = [c["id"] for c in check_rubric(b.rubric, no_loss)["structure"] if c["passed"]]
    assert "back_face_loss" not in got and "lateral_zero_flux" in got
    keyword = {"structure": [{"id": "k", "kind": "keyword", "names": ["robin_h"]}]}
    assert check_rubric(keyword, no_loss)["structure"][0]["passed"]


def test_defect_metrics_score_the_footprint(tiny_bundle):
    task = tiny_bundle.to_task()
    n, nz = task.shape[0], task.shape[-1]
    a = np.full((n, n, nz), 0.2)
    a[2:4, 2:4, nz // 2 :] = 0.01  # a low-diffusivity void under the dataset's defect
    m = pvc_defect_metrics(task, a)
    assert m["iou_2d"] == pytest.approx(1.0) and m["dice_2d"] == pytest.approx(1.0)
    assert m["defects_detected"] == m["defects_total"] == 1
    assert 0.0 < m["depth_median_mm"] < task.hidden.rubric["thickness_mm"]
    m0 = pvc_defect_metrics(task, np.full((n, n, nz), 0.2))
    assert m0["defects_detected"] == 0 and m0["recall_2d"] == 0.0


def test_fixed_runs_are_scored_as_real(tiny_bundle, tmp_path):
    from nefi.scientist.runner import run_job
    from nefi.scientist.sandbox import EVIDENCE_FILE, MODEL_FILE, Job

    task = tiny_bundle.to_task()
    task_dir = task.public().save(tmp_path / "task", include_hidden=False)
    deterministic = torch.are_deterministic_algorithms_enabled()
    rows = []
    for cond, src in (
        ("literal", tiny_bundle.literal_source),
        ("oracle", tiny_bundle.oracle_source),
    ):
        work = tmp_path / cond / "experiment"
        work.mkdir(parents=True)
        (work / MODEL_FILE).write_text(src)
        job = Job(model_id=cond, task_dir=str(task_dir), seed=0, device="cpu", budget=6,
                  figures=False)  # fmt: skip
        try:
            packet = run_job(work, job)
        finally:
            torch.use_deterministic_algorithms(deterministic)
        (work / EVIDENCE_FILE).write_text(packet.to_json())
        res = evaluate(task, work, source=src)
        assert res["ok"] and res["mechanism"] == "real" and res["psnr"] is None
        assert 0.0 <= res["iou_2d"] <= 1.0 and res["defects_total"] == 1
        res.update(condition=cond, seed=0, model="", driver="fixed")
        rows.append(res)
    assert rows[0]["mechanisms_present"] == []
    assert "back_face_loss" in rows[1]["mechanisms_present"]
    text = C.results_tables(rows)
    assert "### Real instrument data" in text and "| reference |" in text
    assert "### Mechanism" not in text  # real rows stay out of the hidden-physics tables
    csv_text = C.rows_to_csv(rows)
    assert "offset;gain;back_face_loss;lateral_zero_flux" in csv_text
    assert json.dumps(rows[1]["iou_2d"]) and math.isfinite(rows[1]["chi_holdout"])


def test_agent_session_is_scored_per_round_and_reported(tiny_bundle, tmp_path, monkeypatch):
    import nefi.scientist.sandbox as sandbox_mod
    import nefi.scientist.session as session_mod
    from nefi.scientist.bench.evaluate import write_result
    from nefi.scientist.session import Session, SessionConfig

    monkeypatch.setattr(sandbox_mod, "run", _inprocess_run)
    monkeypatch.setattr(session_mod, "sandbox_run", _inprocess_run)
    task = tiny_bundle.to_task()
    hidden_dir = task.save(tmp_path / "_hidden" / "real_pvc_thermography" / "seed0")
    run_dir = tmp_path / "flash_thermography_plate" / "scientist" / "seed0"
    cfg = SessionConfig(max_rounds=2, budget=6, device="cpu")
    s = Session.create(hidden_dir, run_dir, cfg, driver="external", agent_model="test-agent")
    assert not any((run_dir / "task" / n).exists() for n in ("hidden.yaml", "hidden.npz"))
    ids = [s.propose(src, note="hypothesis").model_id for src in (
        tiny_bundle.literal_source, tiny_bundle.oracle_source)]  # fmt: skip
    for mid in ids:
        assert s.experiment(mid).packet.ok
    s.finish(ids[1], summary="counts = offset + gain x heat", physics="offset, gain, Robin")
    res = evaluate(task, run_dir)
    assert res["mechanism"] == "real" and res["model_id"] == ids[1]
    assert [d["model_id"] for d in res["rounds_detail"]] == ids
    assert all("iou_2d" in d and d["psnr"] is None for d in res["rounds_detail"])
    assert "flash_nonuniform" in res["mechanisms_present"]
    res.update(condition="scientist", seed=0, model="", driver="external", agent_model="test")
    write_result(run_dir / C.RESULT_FILE, res)
    text = C.report(tmp_path)
    assert "### Real instrument data" in text and "external: test" in text
    csv_rows = C.read_results_csv(tmp_path / C.RESULTS_CSV)
    assert csv_rows[0]["mechanisms_present"].split(";")[:2] == ["offset", "gain"]
    assert csv_rows[0]["defects_total"] == 1


# =============================================================================================
# the recording (local data only)
# =============================================================================================
@pytest.mark.slow
@pytest.mark.skipif(
    not T.data_available("pvc", "irtpvc", f"{T.REAL_PVC['sequence']}.mat"),
    reason="PVC-Infrared data not found under $NEFI_DATA/pvc/irtpvc",
)
def test_recorded_sequence_builds_the_task(tmp_path):
    b = T.generate("real_pvc_thermography", 0, "default")
    assert b.shape == (32, 32, T.REAL_PVC["nz"]) and tuple(b.y.shape) == (12, 32, 32)
    assert b.meta["flash_frame"] == 11 and b.meta["defects"] == 10
    assert 7500.0 < float(b.y.min()) and float(b.y.max()) < 12000.0  # raw counts
    assert int(b.arrays["defect_mask"].sum()) > 50
    d = b.to_task().save(tmp_path / "task")
    assert Task.has_hidden(d) and Task.load(d, hidden=False).hidden is None
    tiny = T.generate("real_pvc_thermography", 1, "tiny")
    assert tuple(tiny.y.shape) == (4, 8, 8)
    assert Path(T.data_root(*T.REAL_PVC["path"])).is_dir()
