"""nefi.scientist workflow v2: residual screening, mechanism blocks, parallel candidates, warm
starts and polishing.

Tiny and on the CPU: screening on synthetic residuals with a planted mechanism, the building
blocks of ``nefi.scientist.mechanisms`` (values, shapes, gradients, bounds), the model-file
allow-list for them, warm starts through the real runner in this process, and the bookkeeping of
parallel experiments, screens and polishes with a stand-in sandbox.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from nefi.cli import main
from nefi.scientist import sandbox
from nefi.scientist.evidence import (
    EvidencePacket,
    ResidualStats,
    RunStats,
    is_accepted,
    make_verdict,
    selection_score,
)
from nefi.scientist.llm import MockBackend
from nefi.scientist.loop import Scientist, ScientistConfig
from nefi.scientist.mechanisms import (
    BLOCKS,
    affine_noise,
    affine_noise_from_levels,
    affine_response,
    beer_lambert,
    bounded_polynomial,
    drift_basis,
    per_slice_drift,
    poisson_gaussian_from_levels,
    poisson_gaussian_noise,
    saturation,
    scatter_kernel,
    separable_gaussian_blur,
    support_mask,
)
from nefi.scientist.model_spec import check_source, load_module
from nefi.scientist.prompts import ATLAS, BLOCK_TABLE, protocol_document, system_prompt
from nefi.scientist.screening import CANDIDATES, ScreeningError, available, screen, screen_markdown
from nefi.scientist.session import Outcome, Session, SessionConfig, SessionError, parallel_plan
from nefi.scientist.task import HoldoutSpec, Task, TaskData

N = 16


# =============================================================================================
# helpers
# =============================================================================================
def _blur_np(a: np.ndarray, sigma: float) -> np.ndarray:
    return separable_gaussian_blur(torch.as_tensor(a), sigma).numpy()


def _shapes(shape=(32, 32)) -> np.ndarray:
    p = np.zeros(shape)
    p[6:14, 8:24] = 1.0
    p[18:28, 4:12] = 0.6
    p[20:26, 18:28] = 0.8
    return p


def _recon(y, p, sigma, hold=None, slice_axis=-1, sigma_map=None, observed=None):
    """The arrays of a ``recon.npz`` (random 10 % hold-out unless ``hold`` is given)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    obs = np.ones(y.shape, bool) if observed is None else np.asarray(observed, bool)
    if hold is None:
        hold = HoldoutSpec(kind="random", fraction=0.1, seed=1).mask(y.shape).numpy()
    hold = np.asarray(hold, bool) & obs
    return {
        "data": y,
        "prediction": p,
        "observed": obs,
        "holdout": hold,
        "fit": obs & ~hold,
        "sigma": np.array(float(sigma)),
        "sigma_map": np.zeros(0) if sigma_map is None else np.asarray(sigma_map, float),
        "slice_axis": np.array(slice_axis),
        "holdout_kind": np.array("random"),
    }


def _packet(model_id, *, chi_fit=1.0, chi_holdout=1.0, structure=0.05, n_params=1, params=None):
    p = EvidencePacket(
        model_id=model_id,
        ok=True,
        sigma=0.01,
        sigma_source="estimated (laplacian)",
        rmse_fit=0.01 * chi_fit,
        chi_fit=chi_fit,
        rmse_holdout=0.01 * chi_holdout,
        chi_holdout=chi_holdout,
        residual=ResidualStats(n=230, structure_score=structure),
        params=dict(params if params is not None else {"gain": 1.2}),
        n_params=n_params,
        n_fit=230,
        n_holdout=26,
        run=RunStats(steps=10, seconds=0.5, setup_seconds=0.1, device="cpu"),
    )
    p.score = selection_score(chi_holdout, chi_fit, structure, n_params)
    p.accepted = is_accepted(chi_holdout, chi_fit, structure)
    p.verdict = make_verdict(p)
    return p


class FakeSandbox:
    """``sandbox.run`` stand-in: records each call (seed, budget, options.json), writes
    placeholder figures and optionally a ``recon.npz``; the packet comes from ``specs``."""

    def __init__(self, specs, recon=None, barrier=None):
        self.specs, self.recon, self.barrier = specs, recon, barrier
        self.calls: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self, model_source, task_dir, workdir, timeout=900.0, *, model_id="model",
                 seed=0, budget=None, **kw):  # fmt: skip
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        opt = workdir / "options.json"
        options = json.loads(opt.read_text()) if opt.is_file() else {}
        with self.lock:
            self.calls.append(
                {
                    "model_id": model_id,
                    "seed": seed,
                    "budget": budget,
                    "timeout": timeout,
                    "options": options,
                    "workdir": str(workdir),
                }  # fmt: skip
            )
        if self.barrier is not None:
            self.barrier.wait(timeout=20)  # every model of the call must be running at once
        for name in sandbox.FIGURE_FILES.values():
            (workdir / name).write_bytes(b"png")
        spec = dict(self.specs[model_id])
        seconds = spec.pop("seconds", 1.0)
        step = spec.pop("seed_step", 0.0)
        spec["chi_holdout"] = spec["chi_holdout"] + step * seed
        if budget == "thorough":  # a polish run fits a little better
            spec["chi_holdout"] -= 0.02
        p = _packet(model_id, params={"gain": 1.2 + 0.01 * seed}, **spec)
        p.figures = dict(sandbox.FIGURE_FILES)
        if self.recon is not None:
            np.savez(workdir / "recon.npz", **self.recon)
            p.recon = "recon.npz"
        return sandbox.SandboxResult(workdir, model_id, 0, False, seconds, p.to_dict())


def _task_dir(tmp_path, name="tiny", shape=(N, N)) -> Path:
    g = torch.Generator().manual_seed(0)
    y = 0.5 + 0.1 * torch.rand(*shape, generator=g)
    return Task(name=name, brief="A camera.", shape=shape, data=TaskData(y), budget=100).save(
        tmp_path / name
    )


def _model(tag: str, extra: str = "") -> str:
    return (
        f'"""Model {tag}."""\nimport torch\n\nPARAMS = {{"gain": {{"init": 1.0, "min": 0.5, '
        f'"max": 2.0}}}}\nPRIOR = "nonnegative"\n{extra}\n\ndef forward(x, p):\n'
        '    return p["gain"] * x\n'
    )


@pytest.fixture
def cli(monkeypatch, capsys):
    monkeypatch.setenv("NEFI_CLI", "argparse")

    def run(*args):
        code = main([str(a) for a in args])
        return code, capsys.readouterr().out

    return run


def _session(tmp_path, monkeypatch, specs, *, recon=None, rounds=6, evidence="full",
             barrier=None, models=3):  # fmt: skip
    import nefi.scientist.session as session_mod

    fake = FakeSandbox(specs, recon=recon, barrier=barrier)
    monkeypatch.setattr(session_mod, "sandbox_run", fake)
    run = tmp_path / f"run_{evidence}"
    s = Session.create(
        _task_dir(tmp_path), run, SessionConfig(max_rounds=rounds, evidence=evidence, seed=0)
    )
    for k in range(models):
        assert s.propose(_model(f"v{k + 1}", f"# variant {k}")).ok
    return s, fake


# =============================================================================================
# residual screening
# =============================================================================================
def test_screen_ranks_a_planted_gain_and_offset_first():
    rng = np.random.default_rng(0)
    p = _blur_np(_shapes(), 1.0)
    y = 1.3 * p + 0.05 + 0.01 * rng.standard_normal(p.shape)
    r = screen(_recon(y, p, 0.01), model_id="v1")
    assert r["best"] == "gain_offset" and r["model_id"] == "v1"
    top = r["candidates"][0]
    assert top["coefficients"]["gain"] == pytest.approx(1.3, rel=0.01)
    assert top["coefficients"]["offset"] == pytest.approx(0.05, abs=0.005)
    assert top["removed_holdout"] > 0.99 and top["chi_holdout_after"] < 1.2
    assert r["baseline"]["chi_holdout"] > 10 and r["baseline"]["n_holdout"] > 0
    assert top["chance"] == pytest.approx(2 / r["baseline"]["n_fit"], rel=1e-3)
    assert "evidence, not a model" in r["caution"] and "gain_offset" in r["verdict"]
    table = screen_markdown(r)
    assert table.startswith("| candidate | k |") and "removed held-out %" in table


def test_screen_finds_a_planted_blur_and_its_width():
    rng = np.random.default_rng(1)
    p = _shapes()
    y = _blur_np(p, 1.5) + 0.01 * rng.standard_normal(p.shape)
    r = screen(_recon(y, p, 0.01))
    assert r["best"] == "blur"
    c = r["candidates"][0]["coefficients"]
    assert c["sigma_px"] == 1.5 and 0.85 < c["alpha"] < 1.15
    assert c["sigma_equivalent_px"] == pytest.approx(1.5, rel=0.1)
    names = [x["name"] for x in r["candidates"]]
    assert names.index("blur") < names.index("shift") < len(names)
    assert names.index("blur") < names.index("gain_offset")
    grid = r["candidates"][0]["detail"]["grid"]
    assert max(grid, key=lambda g: g["removed_fit"])["sigma_px"] == 1.5


def test_screen_recovers_a_planted_drift_on_held_out_frames():
    t, h, w = 12, N, N
    rng = np.random.default_rng(2)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    base = 1.0 + np.exp(-((yy - 7.5) ** 2 + (xx - 7.5) ** 2) / 20.0)
    p = np.stack([base * (1.0 + 0.05 * k / t) for k in range(t)])
    coeffs = [0.03, -0.02, 0.01]
    y = per_slice_drift(torch.as_tensor(p), coeffs, axis=0, basis="poly").numpy()
    y = y + 0.002 * rng.standard_normal(p.shape)
    hold = HoldoutSpec(kind="slices", axis=0, every=4).mask(p.shape).numpy()
    r = screen(_recon(y, p, 0.002, hold=hold, slice_axis=0))
    # a per-frame gain is also read off each frame's border (border_axis0, data_stat)
    assert r["best"] in ("drift_poly", "border_axis0") and r["baseline"]["slice_axis"] == 0
    by = {x["name"]: x for x in r["candidates"]}
    assert min(r["candidates"].index(by[n]) for n in ("drift_poly", "border_axis0")) == 0
    c = by["drift_poly"]["coefficients"]
    assert np.allclose(c["gain_drift"], coeffs, atol=2e-3) and abs(c["gain"] - 1.0) < 2e-3
    assert by["drift_poly"]["removed_holdout"] > 0.95
    # per-frame gains fit the frames they see; the held-out frames get interpolated values
    assert by["slices_axis0"]["coefficients"]["interpolated"] == [2, 6, 10]
    assert by["slices_axis0"]["n_coef"] == 18 and by["drift_poly"]["n_coef"] == 8


def _soft_boxes(shift: float = 0.0, width: float = 1.5) -> np.ndarray:
    """The shapes of :func:`_shapes` with Gaussian-blurred edges, evaluated exactly (erf) with
    the columns shifted by ``shift`` pixels."""
    from scipy.special import erf

    yy, xx = np.meshgrid(np.arange(32.0), np.arange(32.0), indexing="ij")

    def step(t):
        return 0.5 * (1.0 + erf(t / (width * math.sqrt(2.0))))

    out = np.zeros((32, 32))
    for r0, r1, c0, c1, a in ((6, 14, 8, 24, 1.0), (18, 28, 4, 12, 0.6), (20, 26, 18, 28, 0.8)):
        rows = step(yy - r0 + 0.5) - step(yy - r1 + 0.5)
        cols = step(xx - shift - c0 + 0.5) - step(xx - shift - c1 + 0.5)
        out += a * rows * cols
    return out


def test_screen_finds_a_shift_and_a_beer_lambert_map():
    rng = np.random.default_rng(3)
    y = _soft_boxes(0.1) + 0.001 * rng.standard_normal((32, 32))
    r = screen(_recon(y, _soft_boxes(), 0.001))
    assert r["best"] == "shift"
    assert r["candidates"][0]["coefficients"]["shift_px"]["1"] == pytest.approx(0.1, abs=0.01)
    assert abs(r["candidates"][0]["coefficients"]["shift_px"]["0"]) < 0.01
    yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    # a model that predicts line integrals of data that are transmitted intensities
    path = 3.0 * np.exp(-((yy - 15.5) ** 2 + (xx - 15.5) ** 2) / 60.0)[:24]
    data = 1000.0 * np.exp(-path) + 2.0 * rng.standard_normal(path.shape)
    r = screen(_recon(data, path, 2.0))
    by = {x["name"]: x for x in r["candidates"]}
    bl = by["beer_lambert"]
    assert r["best"] == "beer_lambert" and bl["coefficients"]["map"] == "exponential"
    assert bl["coefficients"]["I0"] == pytest.approx(1000.0, rel=0.02)
    assert bl["coefficients"]["rate"] == pytest.approx(-1.0, rel=0.02)
    assert bl["chi_holdout_after"] < 1.3 < by["poly3"]["chi_holdout_after"]


def test_screen_of_white_noise_names_no_mechanism():
    rng = np.random.default_rng(4)
    p = _blur_np(_shapes((64, 64)), 1.0)
    r = screen(_recon(p + 0.01 * rng.standard_normal(p.shape), p, 0.01))
    assert r["best"] is None and "no candidate removes more than 1 %" in r["verdict"]
    assert all(c["removed_holdout"] < 0.01 for c in r["candidates"])
    many = next(c for c in r["candidates"] if c["name"] == "slices_axis0")
    assert many["removed_fit"] > many["removed_holdout"]  # fitted noise does not predict
    assert "warning" not in r


def test_screen_support_finds_signal_predicted_outside_the_object():
    rng = np.random.default_rng(10)
    views, bins = 60, 48
    u = np.arange(bins) - (bins - 1) / 2
    centre = 6.0 * np.cos(np.linspace(0, np.pi, views, endpoint=False))[:, None]
    obj = 2.0 * np.clip(1.0 - ((u[None, :] - centre) / 10.0) ** 2, 0.0, None)  # a disc's shadow
    halo = np.repeat(0.05 * np.exp(-((np.abs(u) - 21.0) ** 2) / 4.0)[None, :], views, axis=0)
    r = screen(_recon(obj + 0.005 * rng.standard_normal(obj.shape), obj + halo, 0.005))
    top = r["candidates"][0]
    assert top["name"].startswith("support") and top["coefficients"]["scale_outside"] < 0.2
    radius = next(c for c in r["candidates"] if c["name"] == "support_radius")
    assert radius["coefficients"]["radius_px"] == pytest.approx(17.0, abs=1.5)
    assert radius["removed_holdout"] > 0.9


def test_screen_warns_when_the_field_absorbed_the_misfit():
    rng = np.random.default_rng(8)
    p = _blur_np(_shapes(), 1.0)
    rec = _recon(p + 0.01 * rng.standard_normal(p.shape), p, 0.01)
    hold = rec["holdout"]
    rec["data"] = rec["data"] + np.where(hold, 0.02 * np.sign(rng.standard_normal(p.shape)), 0.0)
    r = screen(rec)
    assert r["baseline"]["chi_fit"] < 1.15 and r["baseline"]["chi_holdout"] > 2.0
    assert "absorbed the missing physics" in r["warning"]


def test_screen_is_robust_to_nans_masks_and_per_entry_sigma():
    rng = np.random.default_rng(5)
    p = 10.0 + 50.0 * _blur_np(_shapes(), 1.0)
    s = np.sqrt(p)  # Poisson-like σ per entry
    y = 1.3 * p + s * rng.standard_normal(p.shape)
    obs = np.ones(p.shape, bool)
    obs[0, :5] = False
    y[0, :5] = np.nan
    p_bad = p.copy()
    p_bad[0, 0] = np.nan
    r = screen(_recon(y, p_bad, 1.0, sigma_map=s, observed=obs))
    assert r["best"] in ("gain_offset", "poly2", "poly3")
    assert r["baseline"]["n_fit"] + r["baseline"]["n_holdout"] < p.size
    go = next(c for c in r["candidates"] if c["name"] == "gain_offset")
    assert go["coefficients"]["gain"] == pytest.approx(1.3, rel=0.03)
    assert math.isfinite(r["baseline"]["chi_fit"])
    names = {c["name"] for c in screen(_recon(y, p_bad, 1.0, sigma_map=s), ["blur", "slices"])[
        "candidates"]}  # fmt: skip
    assert names <= {"blur", "blur_last", "slices_axis0", "slices_axis1"} and "blur" in names
    with pytest.raises(ScreeningError, match="no candidate matches"):
        screen(_recon(y, p, 1.0), ["nonsense"])
    with pytest.raises(ScreeningError, match="no prediction"):
        screen({"data": y, "prediction": np.zeros(0)})
    assert {"beer_lambert", "support_hull", "lag"} <= set(available(_recon(y, p, 1.0)))
    for name in available(_recon(y, p, 1.0)):
        assert name in CANDIDATES or name.rstrip("0123456789") in CANDIDATES


# =============================================================================================
# mechanism blocks
# =============================================================================================
def test_response_blocks_values_bounds_and_gradients():
    y = torch.linspace(0.0, 2.0, 11, dtype=torch.float64)
    g = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    o = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    out = affine_response(y, g, o)
    out.sum().backward()
    assert torch.allclose(out, 1.5 * y + 0.2) and g.grad == pytest.approx(float(y.sum()))
    assert o.grad == pytest.approx(11.0)
    c = torch.tensor([0.05, -0.02], dtype=torch.float64, requires_grad=True)
    assert torch.allclose(bounded_polynomial(y, [0.0, 0.0], 3, scale=2.0), y)
    bp = bounded_polynomial(y, c, 3, scale=2.0)
    t = y / 2.0
    assert torch.allclose(bp, y + 2.0 * (0.05 * t**2 - 0.02 * t**3))
    bp.sum().backward()
    assert torch.isfinite(c.grad).all() and c.grad.abs().sum() > 0
    huge = bounded_polynomial(torch.tensor([1e6], dtype=torch.float64), [0.1], 2, scale=1.0)
    assert float(huge - 1e6) == pytest.approx(0.1 * 4.0)  # |y/scale| clipped to 2
    with pytest.raises(ValueError, match="order"):
        bounded_polynomial(y, [0.1], 3)
    lv = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    sat = saturation(torch.tensor([0.1, 1.0, 5.0], dtype=torch.float64), lv, 0.02)
    vals = sat.detach().tolist()
    assert vals[0] == pytest.approx(0.1, abs=1e-6) and vals[2] == pytest.approx(1.0, abs=1e-6)
    assert vals[1] < 1.0 and vals[0] < vals[1] < vals[2]
    sat.sum().backward()
    assert torch.isfinite(lv.grad)
    tanh = saturation(torch.tensor([0.5]), 1.0, kind="tanh")
    assert float(tanh) == pytest.approx(math.tanh(0.5))
    i0 = torch.tensor(1000.0, dtype=torch.float64, requires_grad=True)
    bl = beer_lambert(torch.tensor([0.0, 1.0], dtype=torch.float64), i0, 10.0)
    assert bl.tolist() == pytest.approx([1010.0, 10.0 + 1000.0 / math.e])
    bl.sum().backward()
    assert i0.grad == pytest.approx(1.0 + 1.0 / math.e)


def test_drift_blocks_match_their_basis():
    phi = drift_basis(5, 2, "poly")
    assert torch.allclose(phi[0], torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float64))
    assert torch.allclose(phi[1], (3 * phi[0] ** 2 - 1) / 2)
    four = drift_basis(8, 3, "fourier", constant=True)
    assert four.shape == (4, 8) and torch.allclose(four[0], torch.ones(8, dtype=torch.float64))
    assert float(four[1, 2]) == pytest.approx(math.cos(2 * math.pi * 2 / 8), abs=1e-12)
    y = torch.rand(6, 4, 3)
    assert torch.allclose(per_slice_drift(y, [0.0, 0.0]), y)
    c = torch.tensor([0.1, -0.05], requires_grad=True)
    out = per_slice_drift(y, c, axis=0, basis="poly")
    d = c.detach() @ drift_basis(6, 2, "poly", dtype=torch.float32)
    assert torch.allclose(out, y * (1 + d.view(6, 1, 1)), atol=1e-6)
    out.sum().backward()
    assert c.grad.abs().sum() > 0
    off = per_slice_drift(y, [0.5], axis=1, basis="fourier", mode="offset")
    cos = 0.5 * torch.cos(2 * math.pi * torch.arange(4) / 4).view(1, 4, 1)
    assert torch.allclose(off - y, cos.expand_as(y), atol=1e-6)
    with pytest.raises(ValueError):
        per_slice_drift(y, [0.1], mode="scale")


def test_convolution_blocks_conserve_mass_and_differentiate():
    x = torch.zeros(33, 33, dtype=torch.float64)
    x[16, 16] = 1.0
    s = torch.tensor(1.3, dtype=torch.float64, requires_grad=True)
    b = separable_gaussian_blur(x, s)
    assert b.shape == x.shape and float(b.sum()) == pytest.approx(1.0, abs=1e-9)
    assert float(b[16, 16]) == pytest.approx(float(b.max()))
    b[16, 16].backward()
    assert s.grad < 0  # a wider PSF lowers the peak
    only_last = separable_gaussian_blur(x, 2.0, axes=(-1,))
    assert torch.count_nonzero(only_last.sum(1)) == 1  # rows untouched
    per_axis = separable_gaussian_blur(x, [0.5, 2.0])
    support = per_axis > 1e-6 * per_axis.max()
    assert int(support[16].sum()) > int(support[:, 16].sum())  # wider along the last axis
    assert torch.allclose(per_axis.sum(), torch.tensor(1.0, dtype=torch.float64))
    wide_fft = separable_gaussian_blur(x, 20.0, axes=(-1,), padding="zeros")  # 161 taps: FFT
    t = torch.arange(-80, 81, dtype=torch.float64)
    k = torch.exp(-0.5 * (t / 20.0) ** 2)
    k = k / k.sum()
    ref = torch.nn.functional.conv1d(
        torch.nn.functional.pad(x[16].view(1, 1, -1), (80, 80)), k.view(1, 1, -1)
    ).view(-1)
    assert torch.allclose(wide_fft[16], ref, atol=1e-12)
    for pad in ("replicate", "reflect", "zeros", "circular"):
        assert separable_gaussian_blur(x, 1.0, padding=pad).shape == x.shape
    a = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
    halo = scatter_kernel(x, a, 3.0)  # the halo (3 widths) stays inside the grid
    assert torch.allclose(scatter_kernel(x, 0.0, 3.0), x)
    assert float(halo.sum()) == pytest.approx(1.1, abs=1e-6)
    halo.sum().backward()
    assert a.grad == pytest.approx(1.0, abs=1e-6)
    c = torch.complex(x, -x)
    assert separable_gaussian_blur(c, 1.0).is_complex()


def test_support_and_noise_blocks():
    x = torch.ones(21, 21, dtype=torch.float64)
    disc = support_mask(x, 5.0)
    assert int(disc.sum()) == sum(
        1 for i in range(21) for j in range(21) if (i - 10) ** 2 + (j - 10) ** 2 <= 25
    )
    m = torch.zeros(21, 21)
    m[:5] = 1
    assert float(support_mask(x, m).sum()) == 5 * 21
    r = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
    support_mask(x, r, soft=0.5).sum().backward()
    assert r.grad > 0
    cyl = support_mask(torch.ones(3, 21, 21), 5.0, axes=(-2, -1))
    assert torch.equal(cyl[0], cyl[2])
    assert affine_noise(10.0, 0.5, 0.02) == pytest.approx(0.7)
    assert float(poisson_gaussian_noise(torch.tensor(16.0), 1.0, 3.0)) == pytest.approx(5.0)
    assert poisson_gaussian_noise(-1.0, 1.0, 3.0) == pytest.approx(3.0)
    rows = [{"level": lv, "sigma": 0.5 + 0.02 * lv, "n": 64} for lv in (10, 40, 70, 100)]
    assert affine_noise_from_levels(rows) == {"kind": "affine", "a": 0.5, "b": 0.02}
    rows = [{"level": lv, "sigma": math.sqrt(2.0 * lv + 9.0), "n": 64} for lv in (10, 50, 90)]
    assert poisson_gaussian_from_levels(rows) == {
        "kind": "poisson_gaussian",
        "gain": 2.0,
        "read": 3.0,
    }
    assert affine_noise_from_levels(rows[:1]) is None and poisson_gaussian_from_levels([]) is None


def test_model_files_may_import_the_blocks_and_nothing_else_of_the_package():
    body = "\ndef forward(x, p):\n    return x\n"
    ok = [
        "from nefi.scientist.mechanisms import separable_gaussian_blur, affine_response\n",
        "import nefi.scientist.mechanisms as mech\n",
        "from nefi.scientist import mechanisms\n",
    ]
    for head in ok:
        spec, errors = check_source('"""h"""\n' + head + body)
        assert not errors, (head, errors)
    bad = {
        "import nefi.scientist.mechanisms\n": "as mech",
        "from nefi.scientist.session import Session\n": "not allowed",
        "from nefi.scientist import session\n": "not allowed",
        "from nefi.scientist.mechanisms import _per_axis\n": "private",
        "WARM_START = 3\n": "WARM_START",
    }
    for head, match in bad.items():
        spec, errors = check_source('"""h"""\n' + head + body)
        assert spec is None and any(match in e for e in errors), (head, errors)
    spec, errors = check_source('"""h"""\nWARM_START = "model_v2.py"\n' + body)
    assert not errors and spec.warm_start == "v2" and spec.summary()["warm_start"] == "v2"
    assert check_source('"""h"""\nWARM_START = "v2"\n' + body, model_id="v2")[0] is None
    src = (
        '"""Blur and gain."""\nimport torch\nfrom nefi.scientist.mechanisms import '
        "separable_gaussian_blur, affine_response\nimport nefi.scientist.mechanisms as mech\n"
        'PARAMS = {"s": {"init": 1.0, "min": 0.5, "max": 3.0}}\n\n'
        "def forward(x, p):\n"
        '    return mech.saturation(affine_response(separable_gaussian_blur(x, p["s"]), 2.0), '
        "10.0, 0.5)\n"
    )
    mod = load_module(src, filename="model_v1.py")
    out = mod.forward(torch.rand(8, 8), {"s": torch.tensor(1.0)})
    assert out.shape == (8, 8) and bool((out <= 10.0).all())


def test_cheat_sheet_and_atlas_name_existing_blocks_and_candidates():
    text = system_prompt()
    for word in ("screen_residual", "polish_model", "WARM_START", "# Mechanism atlas",
                 "nefi.scientist.mechanisms", "model_ids", "noise.by_level_fits"):  # fmt: skip
        assert word in text, word
    for call, _, _ in BLOCK_TABLE:
        for name in (part.split("(")[0].strip("` ,") for part in call.split("`,")):
            assert name in BLOCKS, name
    names = set(CANDIDATES)
    for _, rows in ATLAS:
        for _, _, screens, _ in rows:
            for c in filter(None, (s.strip() for s in screens.split(","))):
                assert any(n == c or n.startswith(c) or c.startswith(n) for n in names), c
    assert "camera_blur" not in text and "walnut" not in text.lower()
    full = protocol_document({"name": "t", "brief": "b", "unknown": {"field_names": ["x"],
        "shape": [4, 4]}, "data": {"shape": [4, 4], "dtype": "float32", "observed_fraction": 1.0},
        "known": {}, "holdout": "none", "budget": 100}, run_dir="R", max_rounds=3)  # fmt: skip
    assert "scientist-session-screen R v1" in full and "scientist-session-polish R" in full
    misfit = protocol_document({"name": "t", "brief": "b", "unknown": {"field_names": ["x"],
        "shape": [4, 4]}, "data": {"shape": [4, 4], "dtype": "float32", "observed_fraction": 1.0},
        "known": {}, "holdout": "none", "budget": 100}, run_dir="R", max_rounds=3,
        evidence="misfit_only")  # fmt: skip
    assert "scientist-session-screen" not in misfit and "Screening is not available" in misfit


# =============================================================================================
# parallel experiments
# =============================================================================================
SPECS = {
    "v1": {"chi_fit": 0.9, "chi_holdout": 1.6, "structure": 0.3, "seconds": 1.5},
    "v2": {
        "chi_fit": 1.0,
        "chi_holdout": 1.05,
        "structure": 0.05,
        "seconds": 2.5,
        "seed_step": 0.05,
    },  # fmt: skip
    "v3": {"chi_fit": 1.1, "chi_holdout": 1.3, "structure": 0.1, "seconds": 3.0},
    "v4": {"chi_fit": 1.0, "chi_holdout": 1.2, "structure": 0.1, "seconds": 1.0},
}


def test_parallel_plan_falls_back_on_a_busy_gpu(monkeypatch):
    import nefi.scientist.session as session_mod

    monkeypatch.setattr(session_mod, "gpu_free_mb", lambda device="cuda": 3000.0)
    assert parallel_plan(3, "cuda", 2500.0)[0] == 1
    monkeypatch.setattr(session_mod, "gpu_free_mb", lambda device="cuda": 9000.0)
    slots, reason = parallel_plan(3, "cuda", 2500.0)
    assert slots == 3 and "9000 MB free" in reason
    monkeypatch.setattr(session_mod, "gpu_free_mb", lambda device="cuda": None)
    assert parallel_plan(3, "cuda:0")[0] == 1
    assert parallel_plan(1, "cuda") == (1, "one experiment")
    assert parallel_plan(3, "cpu")[0] >= 1


def test_parallel_experiments_run_concurrently_and_count_one_each(tmp_path, monkeypatch, cli):
    import nefi.scientist.session as session_mod

    s, fake = _session(tmp_path, monkeypatch, SPECS, rounds=4, barrier=threading.Barrier(3))
    monkeypatch.setattr(session_mod, "parallel_plan", lambda n, device, need: (n, "test plan"))
    run = s.run_dir
    code, out = cli("scientist-session-experiment", run, "v1", "v2", "v3", "--parallel")
    res = json.loads(out)
    assert code == 0 and [e["model_id"] for e in res["experiments"]] == ["v1", "v2", "v3"]
    assert res["batch"]["slots"] == 3 and res["batch"]["reason"] == "test plan"
    assert "experiments used: 3 of 4" in res["status"]
    s = Session.open(run)
    batches = {e.get("batch") for e in s.state["experiments"]}
    assert s.rounds_used == 3 and len(batches) == 1 and None not in batches
    events = [json.loads(ln)["event"] for ln in (run / "transcript.jsonl").read_text().splitlines()]
    assert events.count("experiment") == 3 and "experiment_batch" in events
    notebook = (run / "notebook.md").read_text()
    assert "ran in one call, 3 at a time" in notebook
    assert all(f"### Evidence {m}" in notebook for m in ("v1", "v2", "v3"))
    compare = json.loads(cli("scientist-session-compare", run)[1].split("\n\n")[0])
    assert [r["model_id"] for r in compare["models"]][0] == "v2" and len(compare["models"]) == 3
    # the call is refused as a whole when it asks for more than is left; repeats are cached
    assert s.propose(_model("v4", "# v4")).ok and s.propose(_model("v5", "# v5")).ok
    n = len(fake.calls)
    assert cli("scientist-session-experiment", run, "v4", "v5")[0] == 2 and len(fake.calls) == n
    assert cli("scientist-session-experiment", run, "v1", "v2", "v3", "v4")[0] == 2
    code, out = cli("scientist-session-experiment", run, "v1,v2")
    assert code == 0 and all("already run" in e["note"] for e in json.loads(out)["experiments"])
    assert len(fake.calls) == n
    outcome = Session.open(run).outcome()
    assert outcome.active_seconds < 1.5 + 2.5 + 3.0  # one call: its wall-clock time, once
    with pytest.raises(SessionError, match="at most 3"):
        s.experiments(["v1", "v2", "v3", "v4"])


def test_sequential_batch_and_api_tool_with_a_list(tmp_path, monkeypatch):
    p = _shapes()
    rng = np.random.default_rng(6)
    recon = _recon(_blur_np(p, 1.5) + 0.01 * rng.standard_normal(p.shape), p, 0.01)
    import nefi.scientist.session as session_mod

    fake = FakeSandbox(SPECS, recon=recon)
    monkeypatch.setattr(session_mod, "sandbox_run", fake)
    script = [
        {"tool": "inspect_data", "input": {}},
        {"tool": "propose_model", "input": {"source": _model("a", "# a")}},
        {"tool": "propose_model", "input": {"source": _model("b", "# b")}},
        {"tool": "run_experiment", "input": {"model_ids": ["v1", "v2"]}},
        {"tool": "screen_residual", "input": {"model_id": "v1", "candidates": ["blur"]}},
        {"tool": "polish_model", "input": {"model_id": "v2", "restarts": 1}},
        {"tool": "finish", "input": {"model_id": "v2", "summary": "s", "discovered_physics": "p"}},
    ]
    task = Task.load(_task_dir(tmp_path), hidden=False)
    cfg = ScientistConfig(max_rounds=4, run_dir=str(tmp_path / "api"), device="cpu")
    outcome = Scientist(task, MockBackend(script), cfg).run()
    assert outcome.stop_reason in ("finished", "converged") and outcome.rounds == 3
    assert sorted(c["seed"] for c in fake.calls if c["budget"] == "thorough") == [0, 1]
    assert "v2" in outcome.polished and outcome.finish["model_id"] == "v2"
    events = [
        json.loads(ln) for ln in (tmp_path / "api" / "transcript.jsonl").read_text().splitlines()
    ]
    results = {e["name"]: e for e in events if e["event"] == "tool_result"}
    assert results["run_experiment"]["data"]["model_ids"] == ["v1", "v2"]
    assert results["screen_residual"]["data"]["best"] == "blur"
    assert not results["polish_model"]["is_error"]
    assert {"screen", "experiment_batch", "polish"} <= {e["event"] for e in events}


class _Scripted:
    """A backend that sends scripted tool calls whatever the loop asks (no shortcut to finish)."""

    name = "scripted"

    def __init__(self, steps):
        self.steps, self.i, self.prompts = list(steps), 0, []

    def complete(self, *, system, messages, tools, max_tokens):
        from nefi.scientist.llm import Usage, completion_from_blocks

        last = messages[-1]["content"]
        self.prompts.append(last if isinstance(last, str) else json.dumps(last, default=str))
        step = self.steps[self.i]
        self.i += 1
        calls = step if isinstance(step, list) else [step]
        blocks = [
            {"type": "tool_use", "id": f"toolu_{self.i:03d}_{j}", "name": name, "input": args}
            for j, (name, args) in enumerate(calls)
        ]
        return completion_from_blocks(blocks, stop_reason="tool_use", usage=Usage(requests=1))


def test_loop_allows_one_polish_after_converging(tmp_path, monkeypatch):
    import nefi.scientist.session as session_mod

    fake = FakeSandbox(SPECS)
    monkeypatch.setattr(session_mod, "sandbox_run", fake)
    sources = [_model(f"m{k}", f"# m{k}") for k in range(4)]
    steps = [("propose_model", {"source": s}) for s in sources]
    steps += [("run_experiment", {"model_id": m}) for m in ("v1", "v2", "v4")]
    steps += [
        [  # the turn after the request to finish: a new model is refused, a polish is not
            ("propose_model", {"source": _model("late", "# late")}),
            ("polish_model", {"model_id": "v2", "restarts": 1}),
        ],
        ("finish", {"model_id": "v2", "summary": "s", "discovered_physics": "p"}),
    ]
    task = Task.load(_task_dir(tmp_path), hidden=False)
    cfg = ScientistConfig(max_rounds=5, run_dir=str(tmp_path / "loop"), device="cpu")
    backend = _Scripted(steps)
    outcome = Scientist(task, backend, cfg).run()
    assert outcome.stop_reason == "converged" and outcome.finish["model_id"] == "v2"
    assert outcome.rounds == 4 and "v2" in outcome.polished  # three experiments and a polish
    assert len(outcome.models) == 4  # the late proposal was not registered
    asked = [p for p in backend.prompts if "[finish now]" in p]
    assert len(asked) == 2 and "polish_model" in asked[0] and "is polished" in asked[1]
    assert "the investigation is over" in backend.prompts[-1]


# =============================================================================================
# screening and polishing through the session
# =============================================================================================
def test_screen_command_stores_and_repeats(tmp_path, monkeypatch, cli):
    p = _shapes()
    rng = np.random.default_rng(7)
    recon = _recon(_blur_np(p, 1.5) + 0.01 * rng.standard_normal(p.shape), p, 0.01)
    s, fake = _session(tmp_path, monkeypatch, SPECS, recon=recon)
    run = s.run_dir
    assert cli("scientist-session-screen", run, "v1")[0] == 2  # not run yet
    assert cli("scientist-session-experiment", run, "v1")[0] == 0
    code, out = cli("scientist-session-screen", run, "v1")
    head, table = out.split("\n\n", 1)
    res = json.loads(head)
    assert code == 0 and res["best"] == "blur" and "| candidate |" in table
    assert Session.open(run).rounds_used == 1  # a screen uses no experiment
    code, out = cli("scientist-session-screen", run, "v1")
    assert "already run" in out.split("\n\n")[0]
    code, out = cli("scientist-session-screen", run, "v1", "--candidates", "blur,shift")
    assert {c["name"] for c in json.loads(out.split("\n\n")[0])["candidates"]} == {
        "blur", "blur_last", "shift", "shift_drift"}  # fmt: skip
    assert len(list((run / "screens").glob("v1*.json"))) == 2
    assert "### Screen v1" in (run / "notebook.md").read_text()
    assert cli("scientist-session-screen", run, "v1", "--candidates", "nonsense")[0] == 2


def test_polish_bookkeeping_and_finish_prefers_the_polished_evidence(tmp_path, monkeypatch, cli):
    s, fake = _session(tmp_path, monkeypatch, SPECS, rounds=4)
    run = s.run_dir
    assert cli("scientist-session-polish", run, "v2")[0] == 2  # not run yet
    assert cli("scientist-session-experiment", run, "v1")[0] == 0
    assert cli("scientist-session-experiment", run, "v2")[0] == 0
    code, out = cli("scientist-session-polish", run, "v2", "--restarts", "2")
    res = json.loads(out)
    assert code == 0 and res["polish"]["seeds"] == [0, 1, 2] and res["polish"]["n_ok"] == 3
    pol = [c for c in fake.calls if c["budget"] == "thorough"]
    assert sorted(c["seed"] for c in pol) == [0, 1, 2]  # the runs may run concurrently
    assert all(c["options"].get("budget_override") for c in pol)
    assert pol[0]["timeout"] > 900.0  # the limit grows with the budget
    assert res["polish"]["params_mean"]["gain"] == pytest.approx(1.21)
    assert res["polish"]["params_std"]["gain"] == pytest.approx(0.01)
    assert res["polish"]["best_seed"] == 0 and res["polish"]["before"]["chi_holdout"] == 1.05
    s = Session.open(run)
    assert s.rounds_used == 3 and s.packet("v2").params["gain"] == pytest.approx(1.2)
    assert (run / "evidence" / "v2_polished.json").is_file()
    assert (run / "evidence" / "v2_polish.json").is_file()
    assert (run / "figures" / "v2_polished_panel.png").is_file()
    rows = {r["model_id"]: r for r in s.compare()["models"]}
    assert rows["v2"]["polished"] and rows["v2"]["params_std"]["gain"] == pytest.approx(0.01)
    n = len(fake.calls)
    code, out = cli("scientist-session-polish", run, "v2")
    assert code == 0 and "already polished" in out and len(fake.calls) == n
    code, out = cli("scientist-session-finish", run, "v2", "--summary", "s", "--physics", "p")
    summary = json.loads(out)
    assert summary["polished"] and summary["params_std"]["gain"] == pytest.approx(0.01)
    outcome = Outcome.load(run)
    v2 = next(p for p in outcome.packets if p.model_id == "v2")
    assert v2.chi_holdout == pytest.approx(1.03)  # the polished run, not the experiment (1.05)
    assert outcome.best_model_id == "v2" and outcome.best_evidence.chi_holdout == pytest.approx(
        1.03
    )
    assert outcome.polished["v2"]["restarts"] == 2 and outcome.rounds == 3
    assert len(outcome.packets) == 2  # one entry per model; v2's is its polished evidence
    assert "### Polish v2" in (run / "notebook.md").read_text()


def test_misfit_only_sessions_refuse_screens_and_hide_withheld_fields(tmp_path, monkeypatch, cli):
    s, fake = _session(tmp_path, monkeypatch, SPECS, evidence="misfit_only")
    run = s.run_dir
    printed = [cli("scientist-session-experiment", run, "v1", "v2")[1]]
    assert cli("scientist-session-screen", run, "v1")[0] == 2
    printed.append(cli("scientist-session-polish", run, "v2", "--restarts", "1")[1])
    printed.append((run / "notebook.md").read_text())
    for text in printed:
        for word in ("chi_holdout", "χ_holdout", "score", "accepted"):
            assert word not in text, word
    with pytest.raises(SessionError, match="withholds"):
        Session.open(run).screen("v1")


# =============================================================================================
# warm starts
# =============================================================================================
WARM_BASE = '''"""A Gaussian PSF of unknown width and a dark offset."""
import torch
from nefi.scientist.mechanisms import separable_gaussian_blur

PARAMS = {
    "sigma_psf": {"init": 2.0, "min": 0.3, "max": 4.0, "log": True},
    "offset": {"init": 0.0, "min": -0.5, "max": 0.5},
}
PRIOR = "nonnegative + piecewise_constant"
NOISE = "auto"
REPRESENTATION = "{rep}"
{warm}

def forward(x, p):
    return separable_gaussian_blur(x, p["sigma_psf"], padding="zeros") + p["offset"]
'''


def _warm_model(rep: str, warm: str) -> str:
    return WARM_BASE.replace("{rep}", rep).replace("{warm}", warm)


def _inprocess_run(model_source, task_dir, workdir, timeout=900.0, *, model_id="model", seed=0,
                   device="auto", holdout=True, budget=None, figures=True, limits=None,
                   python=None, env=None):  # fmt: skip
    """``sandbox.run`` without the subprocess: the real runner in this process."""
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
    return SandboxResult(workdir, model_id, 0, False, 0.0, packet.to_dict())


def test_warm_start_round_trip_through_the_runner(tmp_path, monkeypatch):
    import nefi.scientist.session as session_mod

    monkeypatch.setattr(session_mod, "sandbox_run", _inprocess_run)
    x = torch.zeros(N, N)
    x[3:9, 4:12] = 1.0
    x[10:14, 2:7] = 0.6
    g = torch.Generator().manual_seed(0)
    y = separable_gaussian_blur(x, 1.2, padding="zeros") + 0.01 * torch.randn(N, N, generator=g)
    task = Task(name="blur16", brief="A camera.", shape=(N, N), data=TaskData(y), budget=150)
    s = Session.create(task.save(tmp_path / "t"), tmp_path / "run", SessionConfig(max_rounds=4))
    v1 = s.propose(_warm_model("neural", ""))
    assert v1.ok, v1.errors
    p1 = s.experiment(v1.model_id).packet
    assert p1.ok, p1.error
    state = torch.load(s.run_dir / "experiments" / "v1" / "state.pt", weights_only=True)
    assert set(state["params"]) == {"sigma_psf", "offset"} and state["field"]
    assert tuple(state["x"].shape) == (N, N)
    v2 = s.propose(_warm_model("neural", 'WARM_START = "v1"'))
    assert v2.ok and v2.spec.warm_start == "v1"
    p2 = s.experiment(v2.model_id).packet
    init = p2.run.decisions["init"]
    assert p2.ok and "warm start from v1" in init and "field restored" in init, init
    assert "PARAMS sigma_psf, offset" in init
    assert p2.run.loss_curve[0] < 0.25 * p1.run.loss_curve[0]  # it continues from v1
    v3 = s.propose(_warm_model("grid", 'WARM_START = "v1"'))
    p3 = s.experiment(v3.model_id).packet
    init3 = p3.run.decisions["init"]
    assert p3.ok and "field cold (the representation differs)" in init3, init3
    assert "PARAMS sigma_psf, offset" in init3


def test_a_warm_start_at_the_noise_floor_is_kept(tmp_path, monkeypatch):
    import nefi.scientist.session as session_mod

    monkeypatch.setattr(session_mod, "sandbox_run", _inprocess_run)
    g = torch.Generator().manual_seed(1)
    y = 0.5 + 0.2 * torch.rand(N, N, generator=g)
    task = Task(name="flat", brief="A camera.", shape=(N, N), data=TaskData(y), budget=300)
    s = Session.create(task.save(tmp_path / "t"), tmp_path / "run", SessionConfig(max_rounds=3))
    literal = (
        '"""Literal."""\nimport torch\nREPRESENTATION = "grid"\n{warm}\n\ndef forward(x, p):\n'
    )
    literal += "    return x\n"
    p1 = s.experiment(s.propose(literal.replace("{warm}", "")).model_id).packet
    assert p1.ok and p1.run.stop == ["discrepancy"], p1.run.stop
    p2 = s.experiment(s.propose(literal.replace("{warm}", 'WARM_START = "v1"')).model_id).packet
    assert p2.ok and p2.run.steps == 1 and "kept unchanged" in p2.run.decisions["init"]
    assert p2.chi_fit == pytest.approx(p1.chi_fit, rel=1e-4)  # not one optimizer step later
    assert p2.chi_holdout == pytest.approx(p1.chi_holdout, rel=1e-4)


def test_warm_start_bookkeeping_and_refusals(tmp_path, monkeypatch):
    s, fake = _session(tmp_path, monkeypatch, SPECS, models=1)
    bad = s.propose(_model("w", 'WARM_START = "v9"'))
    assert not bad.ok and "WARM_START 'v9' names no registered model" in bad.errors[0]
    warm = s.propose(_model("w", 'WARM_START = "v1"'))
    assert warm.ok and warm.model_id == "v2"
    with pytest.raises(SessionError, match="same call"):
        s.experiments(["v1", "v2"])
    with pytest.raises(SessionError, match="no successful experiment"):
        s.experiment("v2")
    assert s.rounds_used == 0 and not fake.calls
    s.experiment("v1")
    s.experiment("v2")
    ws = fake.calls[-1]["options"]["warm_start"]
    assert ws["model_id"] == "v1" and ws["params"] == {"gain": 1.2} and ws["state"] is None
    assert "warm start" in (s.run_dir / "notebook.md").read_text()


# =============================================================================================
# v2.1: dry runs at proposal, best states of early stops, sharpening, the campaign's lessons
# =============================================================================================
def test_start_level_follows_the_prior_head():
    from nefi.scientist.runner import start_level

    assert start_level("nonnegative + piecewise_constant")[0] == pytest.approx(1.0)
    assert start_level("nonnegative(init=0.02)")[0] == pytest.approx(0.02)
    assert start_level("positive + tv")[0] == pytest.approx(1.0)
    assert start_level("bounded(lo=0.003, hi=0.25) + smooth")[0] == pytest.approx(0.1265)
    level, origin = start_level("unconstrained + tv")
    assert level == 0.0 and "unconstrained" in origin


def _gain_model(body: str) -> str:
    return (
        '"""A gain."""\nimport torch\n\nPARAMS = {"gain": {"init": 1.0, "min": 0.5, "max": 2.0}}\n'
        'PRIOR = "nonnegative"\n\n\ndef forward(x, p):\n' + body
    )


DRY_FAILURES = {
    "nan": ('    return p["gain"] * torch.sqrt(x - 2.0)\n', ["non-finite", "256 NaN"]),
    "inf": (
        '    return -torch.log(torch.exp(-200.0 * x)) * p["gain"]\n',
        ["non-finite", "256 infinite", "−ln 0"],
    ),
    "shape": ('    return p["gain"] * x[:8]\n', ["shape (8, 16)", "shape (16, 16)"]),
    "raise": ('    raise ValueError("boom from the forward")\n', ["boom from", "model_v1.py"]),
    "detached": ('    return p["gain"] * x.detach()\n', ["differentiably"]),
}


def test_propose_dry_runs_the_forward_and_rejects_what_would_fail(tmp_path, cli):
    import tempfile

    task_dir = _task_dir(tmp_path)
    run = tmp_path / "dry"

    def scratch() -> set[Path]:  # dry-run scratch directories of this run
        return set(Path(tempfile.gettempdir()).glob(f"nefi-dry-run-{run.name}-*"))

    before = scratch()
    s = Session.create(task_dir, run, SessionConfig(max_rounds=2))
    for name, (body, words) in DRY_FAILURES.items():
        res = s.propose(_gain_model(body), note=name)
        assert not res.ok and res.errors[0].startswith("dry run: "), (name, res.errors)
        for word in words:
            assert word in res.errors[0], (name, word, res.errors[0])
        assert not res.dry_run["ok"] and res.dry_run["field_level"] == 1.0
    good = s.propose(_gain_model('    return p["gain"] * x\n'))
    assert good.ok and good.model_id == "v1" and good.dry_run["ok"], good.errors
    assert good.dry_run["output_shape"] == [N, N] and good.dry_run["field_level"] == 1.0
    assert good.dry_run["output_range"] == [pytest.approx(1.0, rel=1e-4)] * 2
    assert "dry_run" in good.to_dict() and "nonnegative" in good.dry_run["level_source"]
    # no experiment was used or recorded, and no scratch directory is left behind
    s = Session.open(run)
    assert s.rounds_used == 0 and not s.state["experiments"]
    assert not any((run / "experiments").iterdir())
    assert len(s.state["invalid_proposals"]) == len(DRY_FAILURES) and s.consecutive_invalid == 0
    assert all(not p["dry_run"]["ok"] for p in s.state["invalid_proposals"])
    assert s.state["models"]["v1"]["dry_run"]["ok"]
    assert scratch() == before
    assert "dry run**: forward evaluated once at x = 1" in (run / "notebook.md").read_text()
    # the command line rejects with exit code 1; --no-dry-run registers after the static check
    draft = run / "drafts" / "shape.py"
    draft.write_text(_gain_model(DRY_FAILURES["shape"][0]))
    code, out = cli("scientist-session-propose", run, draft)
    assert code == 1 and json.loads(out)["errors"][0].startswith("dry run: ")
    code, out = cli("scientist-session-propose", run, draft, "--no-dry-run")
    assert code == 0 and json.loads(out)["model_id"] == "v2" and "dry_run" not in json.loads(out)
    assert Session.open(run).state["models"]["v2"]["dry_run"] == "off"
    protocol = (run / "PROTOCOL.md").read_text()
    assert "--no-dry-run" in protocol and "its forward runs once in the sandbox" in protocol
    # a session without dry runs; an older session.json without the setting re-opens
    off = Session.create(task_dir, tmp_path / "off", SessionConfig(max_rounds=1, dry_run=False))
    assert off.propose(_gain_model(DRY_FAILURES["nan"][0])).ok
    assert "dry run of the forward is off" in (tmp_path / "off" / "PROTOCOL.md").read_text()
    state = json.loads((run / "session.json").read_text())
    del state["config"]["dry_run"]
    (run / "session.json").write_text(json.dumps(state))
    assert Session.create(task_dir, run, SessionConfig(max_rounds=2)).config.dry_run


class _EarlyStopSandbox(FakeSandbox):
    """Polish runs whose last stage stopped early and returned to its best state."""

    def __call__(self, *args, **kw):
        from nefi.scientist.runner import best_state_note

        res = super().__call__(*args, **kw)
        if kw.get("budget") == "thorough":
            stage = {"name": "fine", "steps": 801, "best_step": 0, "best_data_loss": 0.0123}
            res.evidence["run"]["stop"] = ["completed", "early_stop"]
            res.evidence["run"]["decisions"] = {"early_stop": best_state_note(stage)}
        return res


def test_polish_rows_name_each_stop_and_the_restored_best_state(tmp_path, monkeypatch, cli):
    import nefi.scientist.session as session_mod
    from nefi.scientist.runner import best_state_note

    note = best_state_note({"name": "fine", "steps": 801, "best_step": 0, "best_data_loss": 0.0123})
    assert "started from (step 0, data loss 0.0123), which was restored" in note
    later = best_state_note({"name": "s", "steps": 400, "best_step": 312, "best_data_loss": 2.0})
    assert "best state it measured (step 312, data loss 2)" in later
    s, _ = _session(tmp_path, monkeypatch, SPECS, rounds=3, models=2)
    monkeypatch.setattr(session_mod, "sandbox_run", _EarlyStopSandbox(SPECS))
    run = s.run_dir
    assert cli("scientist-session-experiment", run, "v2")[0] == 0
    code, out = cli("scientist-session-polish", run, "v2", "--restarts", "1")
    res = json.loads(out)
    stops = [r["stop"] for r in res["polish"]["runs"]]
    assert code == 0 and stops == ["completed, early_stop (best state restored)"] * 2
    assert "which was restored" in res["run"]["decisions"]["early_stop"]
    notebook = (run / "notebook.md").read_text()
    assert "| steps | stop | params |" in notebook
    assert "early_stop (best state restored)" in notebook


def test_screen_names_a_negative_blur_sharpening():
    rng = np.random.default_rng(8)
    p = _blur_np(_shapes(), 1.0)
    y = p + 1.5 * (p - _blur_np(p, 1.0)) + 0.005 * rng.standard_normal(p.shape)
    r = screen(_recon(y, p, 0.005), ["blur"])
    c = next(x for x in r["candidates"] if x["name"] == "blur")
    assert c["coefficients"]["alpha"] < 0 and c["coefficients"]["sharpening"]
    assert c["coefficients"]["sigma_equivalent_px"] < 0
    assert c["summary"].startswith("sharpening (negative blur) by ≈")
    assert "the data are sharper than the prediction" in screen_markdown(r)
    planted = screen(_recon(_blur_np(p, 1.5), p, 0.005), ["blur"])["candidates"][0]
    assert not planted["coefficients"]["sharpening"] and "added PSF" in planted["summary"]


def test_protocol_states_the_dry_run_and_the_campaign_lessons():
    text = system_prompt()
    for words in (
        "a dry run on the CPU",  # the proposal runs the forward once
        "excess sharpness along the detector",  # the CT atlas row
        "fits a NEGATIVE blur",
        "scan the TV",  # a strong default TV and the screen's sharpening
        "is an upper bound where the data have structure finer",  # the shared noise map
        "stopped above the floor",  # warm starts from a model at the noise floor
        "balance between the data term and the prior",  # a NOISE dict
    ):
        assert words in text, words
    assert "walnut" not in text.lower()
    summary = {"name": "t", "brief": "b", "unknown": {"field_names": ["x"], "shape": [4, 4]},
               "data": {"shape": [4, 4], "dtype": "float32", "observed_fraction": 1.0},
               "known": {}, "holdout": "none", "budget": 100}  # fmt: skip
    full = protocol_document(summary, run_dir="/runs/x-run", max_rounds=3)
    assert "run the polish command in the background" in full and "`x-run_`" in full
    assert "--no-dry-run" in full and "at most 120 s" in full
