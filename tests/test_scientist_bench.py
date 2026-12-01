"""Tests of the hidden-physics benchmark (``nefi.scientist.bench``).

Tiny tasks (≤ 16², CPU). Runner-based tests execute ``nefi.scientist.runner.run_job`` in this
process (the sandbox's subprocess is replaced by the ``inprocess_sandbox`` fixture); the tests
that start real sandbox subprocesses are marked ``slow``.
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
from nefi.scientist.bench import commands
from nefi.scientist.bench import tasks as T
from nefi.scientist.bench.baselines import literal_source, oracle_source, run_fixed_model
from nefi.scientist.bench.evaluate import (
    check_rubric,
    evaluate,
    field_metrics,
    name_matches,
    source_facts,
)
from nefi.scientist.model_spec import NuisanceForward, load_module, validate
from nefi.scientist.task import HIDDEN_FILES, Task


# =============================================================================================
# helpers
# =============================================================================================
@pytest.fixture(scope="module")
def tiny_bundles():
    return {name: T.generate(name, 0, "tiny") for name in T.TASK_NAMES}


def _predict(source: str, x: torch.Tensor, values: dict | None = None) -> torch.Tensor:
    spec = validate(source)
    mod = load_module(source, filename="model_test.py")
    nf = NuisanceForward(mod.forward, spec.params)
    with torch.no_grad():
        return nf(x.float(), values)


def _inprocess_run(
    model_source,
    task_dir,
    workdir,
    timeout=900.0,
    *,
    model_id="model",
    seed=0,
    device="auto",
    holdout=True,
    budget=None,
    figures=True,
    limits=None,
    python=None,
    env=None,
):
    """``sandbox.run`` without the subprocess: the real runner (``run_job``) in this process."""
    from nefi.scientist.runner import run_job
    from nefi.scientist.sandbox import EVIDENCE_FILE, JOB_FILE, MODEL_FILE, Job, SandboxResult

    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / MODEL_FILE).write_text(model_source)
    job = Job(
        model_id=model_id,
        task_dir=str(Path(task_dir).resolve()),
        seed=int(seed),
        device="cpu",
        holdout=holdout,
        budget=budget,
        figures=False,
    )
    (workdir / JOB_FILE).write_text(json.dumps(job.to_dict()))
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        packet = run_job(workdir, job)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    (workdir / EVIDENCE_FILE).write_text(packet.to_json())
    return SandboxResult(
        workdir=workdir,
        model_id=model_id,
        returncode=0,
        timed_out=False,
        seconds=0.0,
        evidence=packet.to_dict(),
    )


@pytest.fixture
def inprocess_sandbox(monkeypatch):
    import nefi.scientist.sandbox as sandbox_mod
    import nefi.scientist.session as session_mod

    monkeypatch.setattr(sandbox_mod, "run", _inprocess_run)
    monkeypatch.setattr(session_mod, "sandbox_run", _inprocess_run)
    return _inprocess_run


# =============================================================================================
# tasks
# =============================================================================================
@pytest.mark.parametrize("name", T.TASK_NAMES)
def test_tiny_task_shapes_and_hidden_part(name, tiny_bundles):
    b = tiny_bundles[name]
    assert b.name == name and len(b.shape) == 2 and max(b.shape) <= 16
    assert tuple(b.gt.shape) == b.shape
    assert torch.isfinite(b.y).all() and torch.isfinite(b.gt).all()
    # both reference models map the ground truth to data of the measured shape
    for src in (b.literal_source, b.oracle_source):
        pred = _predict(src, b.gt)
        assert tuple(pred.shape) == tuple(b.y.shape), (name, pred.shape, b.y.shape)
        assert torch.isfinite(pred).all()
    assert tuple(b.arrays["clean"].shape) == tuple(b.y.shape)
    assert b.mechanism and b.truth_params
    assert b.rubric["align"] in ("none", "scale", "offset")
    assert b.rubric["structure"], "every task has a structural check"
    assert b.holdout["kind"] in ("random", "slices")
    task = b.to_task()
    assert task.name == T.PUBLIC_NAMES[name] and name not in task.name
    assert task.hidden.extra["benchmark_task"] == name
    assert task.hidden.extra["literal_source"] == b.literal_source
    assert task.hidden.oracle_source == b.oracle_source
    assert task.hidden.params == b.truth_params
    assert task.holdout_mask().any() and task.fit_mask().any()
    assert name not in task.brief and name.replace("_", " ") not in task.brief


@pytest.mark.parametrize("name", T.TASK_NAMES)
def test_reference_models_validate(name, tiny_bundles):
    b = tiny_bundles[name]
    lit, orc = validate(b.literal_source), validate(b.oracle_source)
    assert lit.hypothesis and orc.hypothesis
    if name == "poisson_counts":
        assert orc.noise == "poisson" and lit.noise == "auto" and not orc.params
    else:
        assert orc.params, "the oracle fits the hidden parameters"
    for k, v in b.truth_params.items():  # the truth lies inside the oracle's boxes
        if k in orc.params:
            assert orc.params[k].min < v < orc.params[k].max, (k, v)


@pytest.mark.parametrize("name", ["ct_transmission", "thermal_psf", "holography_distance"])
def test_briefs_state_runnable_operator_calls(name, tiny_bundles):
    """The nefi calls a brief hands the agent run exactly as written and return the stated
    shape, which is the shape of the data."""
    import nefi

    b = tiny_bundles[name]
    examples = b.meta["code_examples"]
    assert examples
    for ex in examples:
        ns = {"nefi": nefi, "torch": torch}
        for var, shape in ex["given"].items():
            ns[var] = torch.rand(*shape, dtype=torch.float64 if var == "T0" else torch.float32)
        *setup, call = ex["code"]
        for stmt in ex["code"]:
            assert stmt in b.brief, stmt
        for stmt in setup:
            exec(stmt, ns)
        out = eval(call, ns)
        assert tuple(out.shape) == tuple(ex["returns"]) == tuple(b.y.shape), (name, out.shape)
        assert f"shape {tuple(ex['returns'])}" in b.brief


def test_camera_saturation_lens_width_is_stated_in_camera_pixels():
    """The generator blurs the 2× grid with the stated width in camera pixels (twice as many fine
    pixels): an independent recomputation reproduces the clean data to float precision, and the
    oracle on the camera grid, fed the ground truth, fits them best at the stated width."""
    from nefi.instances.deconvolution.phantoms import render
    from nefi.instances.deconvolution.scenes import DeconvolutionScenes

    b = T.generate("camera_saturation", 0, "tiny")
    c = T.CAMERA_SATURATION
    n = b.shape[0]
    assert f"sigma = {c['lens']:g} camera pixels" in b.brief
    scene_rng, _ = T._streams("camera_saturation", 0)
    dom = T._px_domain(n)
    fine = render(DeconvolutionScenes(dom).phantom(scene_rng), dom, (2 * n, 2 * n))

    def blur(img, sigma):  # transfer function on a zero-padded 2× window (sigma in img pixels)
        f0 = torch.fft.fftfreq(2 * img.shape[0], dtype=img.dtype)
        f1 = torch.fft.rfftfreq(2 * img.shape[1], dtype=img.dtype)
        h = torch.exp(-2 * math.pi**2 * sigma**2 * (f0[:, None] ** 2 + f1[None, :] ** 2))
        s = (2 * img.shape[0], 2 * img.shape[1])
        out = torch.fft.irfft2(torch.fft.rfft2(img, s=s) * h, s=s)
        return out[: img.shape[0], : img.shape[1]]

    pixels = torch.nn.functional.avg_pool2d(blur(fine, 2 * c["lens"])[None, None], 2)[0, 0]
    t = torch.tensor(c["exposures"], dtype=torch.float64)[:, None, None]
    reference = torch.tanh(c["scale"] * t * pixels[None]) / c["scale"]
    clean = b.arrays["clean"].double()
    assert float((reference - clean).abs().max()) < 1e-6
    mod = load_module(b.oracle_source, filename="model_oracle.py")
    scale = {"saturation_scale": torch.tensor(c["scale"], dtype=torch.float64)}

    def rms(sigma):
        mod.__dict__["LENS_SIGMA_PX"] = sigma
        return float(torch.sqrt(((mod.forward(b.gt.double(), scale) - clean) ** 2).mean()))

    stated = rms(c["lens"])
    assert stated < 0.25 * c["noise"]
    assert stated < rms(0.9 * c["lens"]) and stated < rms(1.1 * c["lens"])


def test_generation_is_deterministic_per_seed():
    a, b, c = (T.generate("camera_blur", s, "tiny") for s in (0, 0, 1))
    assert torch.equal(a.y, b.y) and torch.equal(a.gt, b.gt)
    assert not torch.equal(a.y, c.y)
    assert T.make_task("deconv_wrong_width", seed=0, size="tiny").holdout.seed == 0
    with pytest.raises(ConfigError, match="unknown benchmark task"):
        T.generate("no_such_task")
    with pytest.raises(ConfigError, match="size"):
        T.generate("camera_blur", 0, "huge")


def test_task_save_load_keeps_hidden_separate(tmp_path):
    task = T.make_task("ct_transmission", seed=0, size="tiny")
    d = task.save(tmp_path / "full")
    assert all((d / f).is_file() for f in HIDDEN_FILES)
    public = Task.load(d, hidden=False)
    assert public.hidden is None and public.name == "few_view_ct"
    loaded = Task.load(d)
    assert loaded.hidden.extra["literal_source"] == literal_source(task)
    assert loaded.hidden.oracle_source == oracle_source(task)
    assert torch.allclose(loaded.hidden.field("x"), task.hidden.field("x"))
    assert loaded.hidden.rubric["params"][0]["id"] == "I0"
    shipped = task.public().save(tmp_path / "public")
    assert not any((shipped / f).exists() for f in HIDDEN_FILES)
    assert literal_source(d) == literal_source(task) and oracle_source(d) == oracle_source(task)


# =============================================================================================
# rubric
# =============================================================================================
def test_name_matching():
    assert name_matches("psf_sigma_px", ["sigma"]) and name_matches("PSFSigma", ["psf"])
    assert name_matches("z1_um", ["z"]) and name_matches("b", ["b"])
    assert not name_matches("gain", ["b", "c"]) and not name_matches("abs_rel", ["b"])
    assert name_matches("saturation_scale", ["sat"])
    assert not name_matches("exposures_s", ["s"]) and name_matches("s_tanh", ["s"])


_BLUR_SRC = '''"""Blur + gain + offset."""
import math
import torch

PARAMS = {
    "sigma": {"init": 1.5, "min": 0.3, "max": 6.0, "log": True},
    "gain": {"init": 1.0, "min": 0.1, "max": 10.0, "log": True},
    "dark_level": {"init": 0.0, "min": -0.5, "max": 0.5},
}
PRIOR = "binary(0, 1)"


def forward(x, p):
    k = torch.exp(-0.5 * (torch.arange(-6.0, 7.0) / p["sigma"]) ** 2)
    k = (k / k.sum()).to(x)
    y = torch.nn.functional.conv2d(x[None, None], k.view(1, 1, -1, 1), padding=(6, 0))
    y = torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1), padding=(0, 6))[0, 0]
    return p["gain"] * y + p["dark_level"]
'''


def test_rubric_camera_blur(tiny_bundles):
    rub = tiny_bundles["camera_blur"].rubric
    truth = {"sigma": 1.8, "gain": 1.3, "dark_level": 0.05}
    assert check_rubric(rub, _BLUR_SRC, truth)["mechanism"] == "recovered"
    r = check_rubric(rub, _BLUR_SRC, {**truth, "sigma": 1.0})
    assert r["mechanism"] == "partial"
    assert next(c for c in r["params"] if c["id"] == "psf_sigma")["passed"] is False
    no_offset = _BLUR_SRC.replace('    "dark_level": {"init": 0.0, "min": -0.5, "max": 0.5},\n', "")
    no_offset = no_offset.replace(' + p["dark_level"]', "")
    assert check_rubric(rub, no_offset, {"sigma": 1.8, "gain": 1.3})["mechanism"] == "partial"
    lit = tiny_bundles["camera_blur"].literal_source
    assert check_rubric(rub, lit, {"gain": 1.3})["mechanism"] == "missing"
    # FWHM in micrometres is accepted too (pixel 0.1 um)
    fwhm = _BLUR_SRC.replace('"sigma"', '"fwhm_um"')
    assert (
        check_rubric(rub, fwhm, {"fwhm_um": 0.42, "gain": 1.3, "dark_level": 0.05})["mechanism"]
        == "recovered"
    )


def test_rubric_saturation_structure(tiny_bundles):
    rub = tiny_bundles["camera_saturation"].rubric
    head = '"""m"""\nimport torch\nPARAMS = {"k": {"init": 1.0, "min": 0.1, "max": 10.0}}\n'
    one_minus_exp = head + "def forward(x, p):\n    return 1.0 - torch.exp(-p['k'] * x)\n"
    assert check_rubric(rub, one_minus_exp, {"k": 1.5})["mechanism"] == "recovered"
    clamp_min = head + "def forward(x, p):\n    return torch.clamp(p['k'] * x, min=0.0)\n"
    assert check_rubric(rub, clamp_min, {"k": 1.5})["structure"][0]["passed"] is False
    clamp_hi = head + "def forward(x, p):\n    return (p['k'] * x).clamp(0.0, 0.67)\n"
    assert check_rubric(rub, clamp_hi, {"k": 1.5})["structure"][0]["passed"] is True
    ceiling = head.replace('"k"', '"ceiling"') + (
        "def forward(x, p):\n    return p['ceiling'] * torch.tanh(x / p['ceiling'])\n"
    )
    assert check_rubric(rub, ceiling, {"ceiling": 0.66})["mechanism"] == "recovered"
    lit = tiny_bundles["camera_saturation"].literal_source  # its blur uses torch.exp
    assert check_rubric(rub, lit, {})["mechanism"] == "missing"


def test_rubric_noise_constants_and_values(tiny_bundles):
    b = tiny_bundles
    assert (
        check_rubric(b["poisson_counts"].rubric, b["poisson_counts"].oracle_source, {})["mechanism"]
        == "recovered"
    )
    assert (
        check_rubric(b["poisson_counts"].rubric, b["poisson_counts"].literal_source, {})[
            "mechanism"
        ]
        == "missing"
    )
    rub = b["deconv_wrong_width"].rubric
    lit = b["deconv_wrong_width"].literal_source  # PSF_SIGMA_PX = 3.6 (the stated value)
    assert check_rubric(rub, lit, {})["mechanism"] == "missing"
    revised = lit.replace("PSF_SIGMA_PX = 3.6", "PSF_SIGMA_PX = 2.4")
    assert check_rubric(rub, revised, {})["mechanism"] == "recovered"
    assert (
        check_rubric(rub, b["deconv_wrong_width"].oracle_source, {"psf_sigma_px": 1.5})["mechanism"]
        == "partial"
    )
    holo = b["holography_distance"]
    hard = holo.literal_source.replace("STAGE_DISTANCES_UM = (30.0, 60.0)", "Z_UM = (42.0, 72.0)")
    hard = hard.replace("STAGE_DISTANCES_UM)", "Z_UM)")
    assert check_rubric(holo.rubric, hard, {})["mechanism"] == "recovered"
    assert check_rubric(holo.rubric, holo.literal_source, {})["mechanism"] == "missing"
    # an unclaimed parameter may match by value alone
    ct = b["ct_transmission"]
    odd = ct.oracle_source.replace('"I0"', '"q"')
    r = check_rubric(ct.rubric, odd, {"q": 1490.0})
    assert r["mechanism"] == "recovered" and "matched by value" in r["params"][0]["detail"]
    broken = check_rubric(ct.rubric, "def forward(x, p:\n", {"I0": 1500.0})
    assert broken["mechanism"] == "missing" and broken["error"]


def test_rubric_knows_the_mechanism_blocks(tiny_bundles):
    """A model that writes the mechanism with a block of ``nefi.scientist.mechanisms`` is scored
    like one that writes it out by hand, and a fitted flash amplitude stands for the gain."""
    b = tiny_bundles
    head = '"""m"""\nimport torch\nfrom nefi.scientist.mechanisms import {names}\n'
    ct_src = (
        head.format(names="beer_lambert")
        + 'PARAMS = {"I0": {"init": 1550.0, "min": 1000.0, "max": 3000.0}}\n'
        + 'def forward(x, p):\n    return beer_lambert(RADON({"mu": x}), p["I0"])\n'
    )
    assert check_rubric(b["ct_transmission"].rubric, ct_src, {"I0": 1510.0})["mechanism"] == (
        "recovered"
    )
    blur_src = (
        head.format(names="affine_response, separable_gaussian_blur")
        + 'PARAMS = {"sigma_psf": {"init": 3.0, "min": 0.5, "max": 6.0},\n'
        + '          "gain": {"init": 1.2, "min": 0.5, "max": 3.0},\n'
        + '          "offset": {"init": 0.05, "min": -0.1, "max": 0.3}}\n'
        + "def forward(x, p):\n"
        + '    y = separable_gaussian_blur(x, p["sigma_psf"], padding="replicate")\n'
        + '    return affine_response(y, p["gain"], p["offset"])\n'
    )
    truth = {"sigma_psf": 1.8, "gain": 1.3, "offset": 0.05}
    assert check_rubric(b["camera_blur"].rubric, blur_src, truth)["mechanism"] == "recovered"
    off = check_rubric(b["camera_blur"].rubric, blur_src, {**truth, "sigma_psf": 1.15})
    assert off["mechanism"] == "partial"  # the block is there, the width is not the true one
    thermal_src = (
        '"""m"""\nimport torch\n'
        + 'PARAMS = {"amp": {"init": 50.0, "min": 20.0, "max": 80.0},\n'
        + '          "sigma_psf": {"init": 1.0, "min": 0.3, "max": 3.0}}\n'
        + "def forward(x, p):\n"
        + '    y = (p["amp"] / 50.0) * HEAT({"alpha": x[..., None]})\n'
        + "    return torch.nn.functional.conv2d(y[:, None], kernel(p), padding=3)[:, 0]\n"
    )
    rub = b["thermal_psf"].rubric
    fitted = {"amp": 42.5, "sigma_psf": 1.25}  # 0.85 × the stated 50 K
    assert check_rubric(rub, thermal_src, fitted)["mechanism"] == "recovered"
    assert check_rubric(rub, thermal_src, {**fitted, "amp": 50.0})["mechanism"] == "partial"


def test_source_facts():
    f = source_facts(
        'NOISE = "Poisson"\nPARAMS = {"a": {"min": 0, "max": 1}}\nZ = (1.0, 2)\nN = 3\n'
        "def forward(x, p):\n    return -torch.expm1(-x)\n"
    )
    assert f.noise == "poisson" and f.param_names == ["a"] and f.one_minus_exp
    assert f.constants["Z"] == [1.0, 2.0] and f.constants["N"] == [3.0]


def test_field_metrics_alignment():
    gt = torch.rand(16, 16)
    assert field_metrics(2.0 * gt, gt, "scale")["psnr"] > 100
    assert field_metrics(gt + 0.3, gt, "offset")["psnr"] > 100
    assert field_metrics(gt + 0.3, gt, "none")["psnr"] < 20
    assert math.isnan(field_metrics(torch.rand(8, 8), gt)["psnr"])


# =============================================================================================
# fixed models through the runner, evaluation
# =============================================================================================
@pytest.mark.parametrize("name", ["camera_blur", "deconv_wrong_width"])
def test_oracle_beats_literal_through_runner(name, tmp_path, inprocess_sandbox):
    task = T.make_task(name, seed=0, size="tiny")
    res = {}
    for cond, src in (("literal", literal_source(task)), ("oracle", oracle_source(task))):
        packet = run_fixed_model(task, src, tmp_path / cond, budget=600, seed=0, model_id=cond)
        assert packet.ok, packet.error
        res[cond] = evaluate(task, tmp_path / cond)
    assert res["oracle"]["mechanism"] == "recovered", res["oracle"]["mechanism_checks"]
    assert res["literal"]["mechanism"] == "missing"
    # on the tiny task with a tiny budget the PSNR ordering holds only up to platform rounding
    assert res["oracle"]["psnr"] >= res["literal"]["psnr"] - 1.0
    full = evaluate(task, tmp_path / "oracle", literal=tmp_path / "literal", oracle=res["oracle"])
    assert full["psnr_gain"] == pytest.approx(res["oracle"]["psnr"] - res["literal"]["psnr"])
    assert full["oracle_gap"] == pytest.approx(0.0)
    assert full["driver"] == "fixed" and full["rounds"] == 1 and full["total_tokens"] == 0
    assert full["public_task"] == T.PUBLIC_NAMES[name] and full["task"] == name


def test_run_fixed_model_reuses_identical_runs(tmp_path, inprocess_sandbox):
    task = T.make_task("camera_blur", seed=0, size="tiny")
    first = run_fixed_model(task, literal_source(task), tmp_path, budget=40, seed=0)
    stamp = (tmp_path / "experiment" / "evidence.json").stat().st_mtime_ns
    again = run_fixed_model(task, literal_source(task), tmp_path, budget=40, seed=0)
    assert (tmp_path / "experiment" / "evidence.json").stat().st_mtime_ns == stamp
    assert again.chi_holdout == pytest.approx(first.chi_holdout)
    assert Path(again.recon).is_absolute()


@pytest.mark.slow
def test_fixed_model_in_a_real_sandbox(tmp_path):
    task = T.make_task("deconv_wrong_width", seed=0, size="tiny")
    packet = run_fixed_model(task, oracle_source(task), tmp_path, budget=300, device="cpu")
    assert packet.ok, packet.error
    r = evaluate(task, tmp_path)
    assert r["mechanism"] == "recovered" and r["psnr"] > 0


# =============================================================================================
# campaign: grid, tables, prepare / collect
# =============================================================================================
def test_grid_shards_and_conditions():
    runs = C.grid(["camera_blur", "ct_transmission"], None, ["m1", "m2"], seeds=2)
    # per task and seed: 2 fixed runs + 4 agent conditions x 2 models
    assert len(runs) == 2 * 2 * (2 + 4 * 2)
    shards = [
        set(C.grid(["camera_blur", "ct_transmission"], None, ["m1", "m2"], 2)[i::3])
        for i in range(3)
    ]
    assert set().union(*shards) == set(runs) and sum(len(s) for s in shards) == len(runs)
    assert C.parse_shard("1/3") == (1, 3) and C.parse_shard(None) == (0, 1)
    with pytest.raises(ConfigError, match="shard"):
        C.parse_shard("3/3")
    assert C.condition_settings("one_shot")["max_rounds"] == 1
    assert C.condition_settings("misfit_only")["evidence"] == "misfit_only"
    assert C.condition_settings("no_images", 4) == {
        "max_rounds": 4,
        "evidence": "full",
        "images": False,
        "flags": ["no_images"],
    }
    lit = next(r for r in runs if r.condition == "literal")
    assert lit.rel_dir() == Path("fluorescence_slide/literal/seed0")
    api = next(r for r in runs if r.driver == "api")
    assert api.rel_dir().parts[-2] == "m1"
    with pytest.raises(ConfigError, match="unknown conditions"):
        C.grid(["camera_blur"], ["literal", "magic"])


def _fake_rows():
    rows = []
    for task, base in (("camera_blur", 16.0), ("nv_background", 22.0)):
        for seed in range(3):
            common = {"task": task, "public_task": T.PUBLIC_NAMES[task], "seed": seed}
            rows.append(
                {
                    **common,
                    "condition": "literal",
                    "driver": "fixed",
                    "psnr": base + seed,
                    "chi_holdout": 2.5,
                    "fit_ok": False,
                    "mechanism": "missing",
                    "rounds": 1,
                }
            )
            rows.append(
                {
                    **common,
                    "condition": "oracle",
                    "driver": "fixed",
                    "psnr": base + 8 + seed,
                    "chi_holdout": 1.0,
                    "fit_ok": True,
                    "mechanism": "recovered",
                    "rounds": 1,
                }
            )
            for model, gain in (("model-a", 6.0), ("model-b", 2.0)):
                rows.append(
                    {
                        **common,
                        "condition": "scientist",
                        "model": model,
                        "driver": "api",
                        "agent_model": model,
                        "psnr": base + gain + seed,
                        "chi_holdout": 1.1,
                        "fit_ok": True,
                        "mechanism": "recovered" if gain > 3 else "partial",
                        "rounds": 3,
                        "total_tokens": 1000 * (seed + 1),
                        "cost_usd": 0.1,
                    }
                )
    return rows  # fmt: skip


def test_report_from_fabricated_results_csv(tmp_path):
    (tmp_path / C.RESULTS_CSV).write_text(C.rows_to_csv(_fake_rows()))
    md = C.report(tmp_path)
    assert (tmp_path / C.REPORT_FILE).read_text() == md
    assert "### By task and condition" in md and "### By model and condition" in md
    rows = C.fill_gains(C.read_results_csv(tmp_path / C.RESULTS_CSV))
    sci = [r for r in rows if r["condition"] == "scientist" and r["model"] == "model-a"]
    assert all(r["psnr_gain"] == pytest.approx(6.0) for r in sci)
    assert all(r["oracle_gap"] == pytest.approx(2.0) for r in sci)
    line = next(ln for ln in md.splitlines() if ln.startswith("| camera_blur | oracle |"))
    assert "| 3 |" in line and "25 ±" in line  # mean PSNR 24 + 1 over seeds 0, 1, 2
    line = next(ln for ln in md.splitlines() if ln.startswith("| model-b | scientist |"))
    assert "| 6 |" in line  # two tasks x three seeds
    assert "| camera_blur | 0/0/3 | 3/0/0 | 3/3/0 |" in md  # recovered / partial / missing
    pytest.importorskip("matplotlib")
    assert (tmp_path / "figures" / "psnr_by_task.png").is_file()


def test_prepare_creates_public_sessions_only(tmp_path):
    runs = C.prepare(
        ["camera_blur", "deconv_wrong_width"],
        [0],
        tmp_path,
        size="tiny",
        conditions=("scientist", "misfit_only", "literal"),
        agent_model="some-agent",
    )
    assert len(runs) == 4  # two tasks x two agent conditions (literal needs no agent)
    man = json.loads((tmp_path / C.MANIFEST_FILE).read_text())
    assert [r["status"] for r in man["runs"]] == ["pending"] * 4
    assert {(f["task"], f["seed"]) for f in man["fixed"]} == {
        ("camera_blur", 0),
        ("deconv_wrong_width", 0),
    }
    assert man["conditions"]["misfit_only"]["evidence"] == "misfit_only"
    for run in runs:
        d = Path(run)
        assert (d / "session.json").is_file() and (d / "task" / "task.yaml").is_file()
        assert not [p for p in d.rglob("*") if p.name in HIDDEN_FILES]
        text = (d / "PROTOCOL.md").read_text() + (d / "session.json").read_text() + str(d)
        assert "camera_blur" not in text and "deconv_wrong_width" not in text
        state = json.loads((d / "session.json").read_text())
        assert state["config"]["max_rounds"] == 6
        if "misfit_only" in run:
            assert state["config"]["evidence"] == "misfit_only"
    hidden = tmp_path / "_hidden" / "camera_blur" / "seed0"
    assert all((hidden / f).is_file() for f in HIDDEN_FILES)
    assert C.prepare(["camera_blur"], [0], tmp_path, size="tiny") == [runs[0]]  # idempotent
    assert len(json.loads((tmp_path / C.MANIFEST_FILE).read_text())["runs"]) == 4


def test_collect_evaluates_an_external_outcome(tmp_path, inprocess_sandbox):
    from nefi.scientist.session import Session

    (run,) = C.prepare(["camera_blur"], [0], tmp_path, size="tiny", budget=600)
    task = Task.load(tmp_path / "_hidden" / "camera_blur" / "seed0")
    s = Session.open(run)
    s.inspect()
    proposed = s.propose(oracle_source(task), note="blur + gain + offset")
    assert proposed.ok, proposed.errors
    assert s.experiment(proposed.model_id).packet.ok
    s.finish(proposed.model_id, summary="fitted", physics="Gaussian PSF, gain, offset")
    md = C.collect(tmp_path, run_fixed=False)
    res = json.loads((Path(run) / C.RESULT_FILE).read_text())
    assert res["driver"] == "external" and res["condition"] == "scientist"
    assert res["mechanism"] == "recovered" and res["rounds"] == 1
    # cost columns count from the agent's first command, not from the prepared session's init
    assert 0.0 <= res["agent_seconds"] <= res["seconds"] and res["active_seconds"] >= 0.0
    rows = C.read_results_csv(tmp_path / C.RESULTS_CSV)
    assert len(rows) == 1 and rows[0]["driver"] == "external" and rows[0]["task"] == "camera_blur"
    assert not rows[0]["agent_model"] and rows[0]["mechanism"] == "recovered"
    assert rows[0]["agent_seconds"] == pytest.approx(res["agent_seconds"], abs=1e-5)
    assert "| camera_blur | scientist |" in md and "agent time (s)" in md
    assert json.loads((tmp_path / C.MANIFEST_FILE).read_text())["runs"][0]["status"] == "done"
    # a result written before the timing columns existed is evaluated again
    old = {k: v for k, v in res.items() if k not in ("agent_seconds", "active_seconds")}
    (Path(run) / C.RESULT_FILE).write_text(json.dumps(old))
    C.collect(tmp_path, run_fixed=False)
    assert "agent_seconds" in json.loads((Path(run) / C.RESULT_FILE).read_text())


@pytest.mark.slow
def test_collect_runs_baselines_in_real_sandboxes(tmp_path):
    C.prepare(["deconv_wrong_width"], [0], tmp_path, size="tiny", budget=150)
    C.collect(tmp_path)
    rows = C.read_results_csv(tmp_path / C.RESULTS_CSV)
    assert {r["condition"] for r in rows} == {"literal", "oracle"}
    assert all(r["driver"] == "fixed" and r["ok"] for r in rows)


@pytest.mark.slow
def test_run_campaign_with_mock_backend_resumes(tmp_path):
    out = C.run_campaign(
        ["camera_blur"],
        ["literal", "scientist"],
        ["mock-model"],
        seeds=1,
        out=tmp_path,
        max_rounds=2,
        mock=True,
        size="tiny",
        budget=60,
        device="cpu",
    )
    rows = C.read_results_csv(out / C.RESULTS_CSV)
    assert {r["condition"] for r in rows} == {"literal", "scientist"}
    sci = next(r for r in rows if r["condition"] == "scientist")
    assert sci["driver"] == "api" and sci["model"] == "mock-model" and sci["rounds"] >= 1
    assert sci["psnr_gain"] is not None
    stamp = (out / sci["run_dir"] / C.RESULT_FILE).stat().st_mtime_ns
    C.run_campaign(["camera_blur"], ["literal", "scientist"], ["mock-model"], seeds=1, out=out,
                   max_rounds=2, mock=True, size="tiny", budget=60, device="cpu")  # fmt: skip
    assert (out / sci["run_dir"] / C.RESULT_FILE).stat().st_mtime_ns == stamp


def test_commands_make_task_and_defaults(tmp_path):
    path = commands.make_task("camera_blur", str(tmp_path / "task"), seed=1)
    task = Task.load(path)
    assert task.shape == (64, 64) and task.hidden is not None and task.meta["seed"] == 1
    d = commands.load_defaults()
    assert d["tasks"] == list(T.TASK_NAMES) and "scientist" in d["conditions"]
    assert commands.builtin_defaults()["seeds"] == 3
    md = commands.report(str(tmp_path))
    assert "no results yet" in md
    assert np.isfinite(task.data.y.numpy()).all()
