"""nefi.scientist: statistics of the measurement as constants of a model file (``data_stat``).

Unit tests of the statistic (shapes, masks, regions, caching, errors), the sandbox's acceptance
of it, the dry run's report, the screen's border candidate, and an integration test on a tiny
CT-like task whose projections have unknown gains and whose outer bins see no object: a model
that reads the gain of every projection off its outer bins is accepted and transfers to a
second recording with other gains, a model with one global gain does not (CPU, seconds).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nefi.scientist import HoldoutSpec, Task, TaskData
from nefi.scientist import data_context as DC
from nefi.scientist.mechanisms import BLOCKS, data_stat
from nefi.scientist.model_spec import check_source, load_module


def _y() -> torch.Tensor:
    return torch.arange(40, dtype=torch.float32).reshape(4, 10)


# =============================================================================================
# the statistic
# =============================================================================================
def test_shapes_regions_and_values():
    y = _y()
    with DC.recording(y):
        whole = data_stat("mean", 0)
        assert whole.shape == (4,) and whole.dtype == torch.float32 and not whole.requires_grad
        assert torch.allclose(whole, y.mean(1))
        assert torch.allclose(data_stat("mean", 1), y.mean(0))
        ends = data_stat("mean", 0, axis=1, edges=2)
        assert torch.allclose(ends, y[:, [0, 1, 8, 9]].mean(1))
    with DC.recording(y):  # a new recording: at most four distinct statistics per model
        assert torch.allclose(data_stat("max", 0, axis=1, edges=2), y[:, 9])
        assert torch.allclose(data_stat("min", per=0, axis=1, index=(2, 5)), y[:, 2])
        med = data_stat("median", 0, axis=1, index=(2, 6))  # the mean of the middle two
        assert torch.allclose(med, y[:, 2:6].median(1)[0] + 0.5)
        neg = data_stat("mean", 0, axis=-1, index=(-4, -1))  # negative indices count from the end
        assert torch.allclose(neg, y[:, 6:9].mean(1))
    with DC.recording(y):
        assert torch.allclose(data_stat("mean", -2, axis=1, edges=1), y[:, [0, 9]].mean(1))
        like = torch.zeros(2, dtype=torch.float64)
        assert data_stat("mean", 0, like=like).dtype == torch.float64
    stack = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)
    with DC.recording(stack):
        v = data_stat("mean", 0, axis=2, edges=1)
        assert v.shape == (2,)
        assert torch.allclose(v, stack[:, :, [0, 7]].reshape(2, -1).mean(1))


def test_observed_mask_held_out_entries_and_caching():
    y = _y()
    obs = torch.ones(4, 10, dtype=torch.bool)
    obs[1, 0] = False  # an unobserved border entry is skipped
    with DC.recording(y, obs) as rec:
        v = data_stat("mean", 0, axis=1, edges=1)
        assert float(v[1]) == pytest.approx(float(y[1, 9]))
        again = data_stat("mean", 0, axis=1, edges=1)
        assert torch.equal(v, again) and len(rec.cache) == 1
        data_stat("mean", 0, axis=1, index=(0, 2))
        used = DC.used_stats()
        assert [u["call"] for u in used] == [
            "data_stat('mean', per=0, axis=1, edges=1)",
            "data_stat('mean', per=0, axis=1, index=(0, 2))",
        ]
        hold = torch.zeros(4, 10, dtype=torch.bool)
        hold[2] = True  # a held-out projection: 2 of its 10 entries lie in the edge region
        assert DC.holdout_coverage(used[:1], hold) == pytest.approx(0.2)
        assert DC.holdout_coverage(used, hold) == pytest.approx(0.3)  # columns 0, 1 and 9
        assert DC.holdout_coverage([], hold) is None
    assert DC.current() is None  # the context manager restores the previous state


def test_errors_are_clear():
    with pytest.raises(DC.DataStatError, match="works only while an experiment"):
        data_stat("mean", 0)
    y = _y()
    obs = torch.ones(4, 10, dtype=torch.bool)
    obs[2, :2] = False
    obs[2, -2:] = False
    with DC.recording(y, obs):
        with pytest.raises(DC.DataStatError, match=r"slice\(s\) 2 along axis 0 have no observed"):
            data_stat("mean", 0, axis=1, edges=2)
        for kw, msg in (
            ({"stat": "std", "per": 0}, "stat must be one of"),
            ({"stat": "mean", "per": 2}, "not an axis"),
            ({"stat": "mean", "per": 0, "axis": 0, "edges": 1}, "is the slice axis"),
            ({"stat": "mean", "per": 0, "edges": 1}, "give axis"),
            ({"stat": "mean", "per": 0, "axis": 1}, "exactly one of"),
            ({"stat": "mean", "per": 0, "axis": 1, "edges": 1, "index": (0, 2)}, "exactly one"),
            ({"stat": "mean", "per": 0, "axis": 1, "edges": 6}, "exceeds"),
            ({"stat": "mean", "per": 0, "axis": 1, "index": (5, 5)}, "selects no entry"),
        ):
            with pytest.raises(DC.DataStatError, match=msg):
                data_stat(**kw)
        for k in range(4):  # four distinct statistics are allowed, a fifth is not
            data_stat("mean", 0, axis=1, index=(3, 4 + k))
        data_stat("mean", 0, axis=1, index=(3, 4))  # a repeat is not a new statistic
        with pytest.raises(DC.DataStatError, match="at most 4 distinct"):
            data_stat("max", 0)


# =============================================================================================
# the sandbox and the dry run
# =============================================================================================
_MODULE_LEVEL = '''"""h"""
import torch
from nefi.scientist.mechanisms import data_stat
import nefi.scientist.mechanisms as mech

LEVEL = data_stat("mean", per=0, axis=1, edges=2)
PRIOR = "nonnegative"


def forward(x, p):
    low = mech.data_stat("min", 0, like=x)
    return x * 0.0 + LEVEL.to(x)[:, None] + 0.0 * low[:, None]
'''


def test_the_sandbox_accepts_data_stat():
    assert "data_stat" in BLOCKS
    spec, errors = check_source(_MODULE_LEVEL)
    assert errors == [] and spec is not None
    with DC.recording(_y()):
        mod = load_module(_MODULE_LEVEL, filename="model_v1.py")
        out = mod.forward(torch.ones(4, 10), {})
    assert torch.allclose(out, _y()[:, [0, 1, 8, 9]].mean(1)[:, None].expand(4, 10))


def test_the_dry_run_reports_data_stat_problems(tmp_path):
    from nefi.scientist.runner import DryRunError, dry_run_job
    from nefi.scientist.sandbox import MODEL_FILE, Job

    mask = torch.ones(4, 10)
    mask[1, :2] = 0.0
    mask[1, -2:] = 0.0
    task = Task(name="t", brief="b", shape=(4, 10), data=TaskData(_y(), mask=mask), budget=50)
    task_dir = task.save(tmp_path / "task")
    (tmp_path / MODEL_FILE).write_text(_MODULE_LEVEL)
    job = Job(model_id="v1", task_dir=str(task_dir), dry_run=True)
    ok_task = Task(name="t", brief="b", shape=(4, 10), data=TaskData(_y()), budget=50)
    ok_job = Job(model_id="v1", task_dir=str(ok_task.save(tmp_path / "ok")), dry_run=True)
    deterministic = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    try:
        with pytest.raises(DryRunError, match="no observed entry in the region"):
            dry_run_job(tmp_path, job)
        info = dry_run_job(tmp_path, ok_job)
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)
    assert info["data_stats"] == [
        "data_stat('mean', per=0, axis=1, edges=2)",
        "data_stat('min', per=0)",
    ]
    assert DC.current() is None


# =============================================================================================
# a tiny CT-like task: unknown gains per projection, outer bins without object
# =============================================================================================
V, B, K, EDGE = 24, 24, 12, 4
SIGMA = 0.5
_GAIN_MODEL = '''"""Transmission I0·exp(−W x) with {what}."""
import torch
from nefi.scientist.mechanisms import data_stat

G = torch.Generator().manual_seed(3)
W = torch.rand({V}, {inner}, {K}, generator=G) / {K}
{level}
PARAMS = {params}
PRIOR = "nonnegative"
NOISE = "auto"
REPRESENTATION = "grid"


def forward(x, p):
    path = torch.einsum("vbk,k->vb", W.to(x), x)
    side = torch.zeros({V}, {edge}, device=x.device, dtype=x.dtype)
    full = torch.cat([side, path, side], 1)
    return {gain} * torch.exp(-full)
'''


def _source(per_view: bool) -> str:
    common = dict(V=V, K=K, inner=B - 2 * EDGE, edge=EDGE)
    if per_view:
        return _GAIN_MODEL.format(
            what="the open beam of every projection read off its outer bins",
            level=f'I0 = data_stat("mean", per=0, axis=1, edges={EDGE})',
            params="{}",
            gain="I0.to(x)[:, None]",
            **common,
        )
    return _GAIN_MODEL.format(
        what="one global open-beam level",
        level="",
        params='{"gain": {"init": 100.0, "min": 50.0, "max": 200.0, "log": True}}',
        gain='p["gain"]',
        **common,
    )


def _ct_task(gains: np.ndarray, seed: int) -> Task:
    from nefi.scientist.task import HiddenTruth

    g = torch.Generator().manual_seed(3)
    w = torch.rand(V, B - 2 * EDGE, K, generator=g) / K
    x = torch.linspace(0.5, 2.0, K)
    path = torch.einsum("vbk,k->vb", w, x)
    full = torch.cat([torch.zeros(V, EDGE), path, torch.zeros(V, EDGE)], 1)
    clean = torch.as_tensor(gains, dtype=torch.float32)[:, None] * torch.exp(-full)
    noise = torch.randn(V, B, generator=torch.Generator().manual_seed(seed))
    return Task(
        name="tiny_ct",
        brief="b",
        shape=(K,),
        data=TaskData(clean + SIGMA * noise, noise_std=SIGMA),
        holdout=HoldoutSpec(kind="slices", axis=0, every=6),
        budget=400,
        hidden=HiddenTruth(gt=x, rubric={}),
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


def test_per_projection_levels_are_accepted_and_transfer(tmp_path, monkeypatch):
    import nefi.scientist.sandbox as sandbox_mod
    from nefi.scientist.bench.transfer import transfer_test
    from nefi.scientist.screening import screen

    monkeypatch.setattr(sandbox_mod, "run", _inprocess_run)
    rng = np.random.default_rng(1)
    first = _ct_task(100.0 * (1.0 + 0.001 * rng.standard_normal(V)), seed=0)  # a steady source
    steps = np.where(np.arange(V) < V // 2, 0.85, 1.15)  # the second scan drifts and steps
    # the same noise draw, so the two χ differ only by what the models make of the gains
    second = _ct_task(100.0 * steps * (1.0 + 0.03 * rng.standard_normal(V)), seed=0)

    stat, _ = _run(first, _source(True), tmp_path, "stat")
    assert stat.ok and stat.accepted, stat.verdict
    assert stat.n_params == 1 and [s["call"] for s in stat.data_stats] == [
        f"data_stat('mean', per=0, axis=1, edges={EDGE})"
    ]
    assert stat.data_stat_holdout_fraction == pytest.approx(2 * EDGE / B)
    view = stat.agent_view()
    assert view["data_stats"] and "data_stat_holdout_fraction" in view
    glob, gwork = _run(first, _source(False), tmp_path, "global")
    assert glob.ok and glob.accepted, glob.verdict  # one level is enough on a steady source

    res_stat = transfer_test("tiny_ct", _source(True), {}, tmp_path / "t_stat", "reinvert",
                             recording=second, device="cpu")  # fmt: skip
    res_glob = transfer_test("tiny_ct", _source(False), dict(glob.params), tmp_path / "t_glob",
                             "reinvert", recording=second, device="cpu")  # fmt: skip
    assert res_stat["ok"] and res_glob["ok"]
    assert res_stat["transfer_chi"] == pytest.approx(stat.chi_holdout, rel=0.10)
    assert res_glob["transfer_chi"] > 1.5 * glob.chi_holdout

    # the screen of the global model on the second recording finds the per-projection level
    on_second, w2 = _run(second, _source(False), tmp_path, "global_second")
    r = screen(w2 / "recon.npz", ["border"])
    top = r["candidates"][0]
    assert top["name"] == "border_axis0" and top["removed_holdout"] > 0.5
    assert f"data_stat('mean', per=0, axis=1, edges={2})" in top["description"]
