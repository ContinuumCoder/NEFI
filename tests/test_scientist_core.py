"""nefi.scientist: model-file contract, sandbox, evidence, tasks, the loop, sessions, backends."""

import base64
import io
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nefi.cli import main
from nefi.scientist import (
    EvidencePacket,
    HiddenTruth,
    HoldoutSpec,
    MockBackend,
    ModelValidationError,
    Outcome,
    ReplayBackend,
    Scientist,
    ScientistConfig,
    Task,
    TaskData,
    sandbox,
    validate,
)
from nefi.scientist.evidence import (
    ResidualStats,
    best_packet,
    compute_evidence,
    data_summary,
    is_accepted,
    make_verdict,
    plot_data,
    plot_panel,
    rank_packets,
    residual_stats,
    selection_score,
)
from nefi.scientist.llm import (
    FALLBACK_BETA,
    LITERAL_MODEL,
    PRICES_PER_MTOK,
    REVISED_MODEL,
    AnthropicBackend,
    LLMError,
    completion_from_blocks,
    image_block,
)
from nefi.scientist.model_spec import (
    DESIGN_EXAMPLE,
    EXAMPLE_SOURCE,
    NuisanceForward,
    ParamSpec,
    check_source,
    load_module,
)
from nefi.scientist.prompts import status_line
from nefi.scientist.runner import effective_budget
from nefi.scientist.session import Session, SessionConfig

N = 16
HEADER = 'import torch\nPRIOR = "nonnegative"\n'


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = torch.arange(-6, 7, dtype=torch.float32)
    k = torch.exp(-0.5 * (r / sigma) ** 2)
    k = k / k.sum()
    y = torch.nn.functional.conv2d(x[None, None], k.view(1, 1, -1, 1), padding=(6, 0))
    return torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1), padding=(0, 6))[0, 0]


@pytest.fixture(scope="module")
def blur_task(tmp_path_factory):
    """16×16 shapes behind a Gaussian blur the brief does not mention (σ = 1.2 px)."""
    x = torch.zeros(N, N)
    x[3:9, 4:12] = 1.0
    x[10:14, 2:7] = 0.6
    g = torch.Generator().manual_seed(0)
    y = _blur(x, 1.2) + 0.01 * torch.randn(N, N, generator=g)
    task = Task(
        name="blur16",
        brief="A fluorescence camera: pixel values are proportional to the emission.",
        shape=(N, N),
        data=TaskData(y),
        budget=300,
        hidden=HiddenTruth(
            gt=x,
            mechanism="Gaussian PSF",
            params={"sigma_psf": 1.2},
            rubric={"sigma_psf": {"rel_tol": 0.25}},
            oracle_source=REVISED_MODEL,
        ),
    )
    d = tmp_path_factory.mktemp("tasks") / "blur16"
    task.save(d)
    return task, d


# =============================================================================================
# model files
# =============================================================================================
def test_validate_accepts_the_documented_examples():
    for src in (DESIGN_EXAMPLE, EXAMPLE_SOURCE, LITERAL_MODEL, REVISED_MODEL):
        spec = validate(src, model_id="v1")
        assert spec.model_id == "v1"
    spec = validate(EXAMPLE_SOURCE)
    assert set(spec.params) == {"sigma_psf", "offset"} and spec.n_params == 2
    s = spec.params["sigma_psf"]
    assert (s.min, s.max, s.log, s.init) == (0.3, 6.0, True, 1.5)
    assert spec.prior == "nonnegative + piecewise_constant" and spec.noise == "auto"
    assert spec.representation == "neural" and spec.budget is None  # None: the task budget
    assert validate(DESIGN_EXAMPLE).budget == "default"
    assert effective_budget("thorough", None, (N, N)) == "thorough"
    assert effective_budget("thorough", "quick", (N, N)) == "quick"
    assert effective_budget(100, "default", (N, N)) == 100
    assert spec.hypothesis.startswith("The camera blurs") and not spec.warnings
    # the design sketch validates; its placeholder body never reads the parameters
    assert any("never read" in w for w in validate(DESIGN_EXAMPLE).warnings)
    # defaults when constants are omitted
    spec = validate('"""h"""\ndef forward(x, p):\n    return x\n')
    assert spec.params == {} and spec.prior == "nonnegative" and spec.noise == "auto"


BAD_SOURCES = [
    ("import os\n" + HEADER + "def forward(x, p):\n    return x\n", "import of 'os'"),
    ("import subprocess\ndef forward(x, p):\n    return x\n", "import of 'subprocess'"),
    (HEADER + "def forward(x, p):\n    open('f.txt')\n    return x\n", "'open' is not allowed"),
    (HEADER + "def forward(x, p):\n    exec('y = 1')\n    return x\n", "'exec' is not allowed"),
    (HEADER + "def forward(x, p):\n    return eval('x')\n", "'eval' is not allowed"),
    (HEADER + "def forward(x, p):\n    return getattr(torch, 'load')('f')\n", "'getattr'"),
    (HEADER + "def forward(x, p):\n    return torch.load('f.pt')\n", "attribute '.load'"),
    ("import numpy as np\ndef forward(x, p):\n    np.save('a', x)\n    return x\n", "'.save'"),
    (HEADER + "def forward(x, p):\n    return x.__class__\n", "private attribute"),
    (HEADER + "def forward(x, p):\n    return torch.serialization.os\n", "not allowed"),
    ("from torch import *\ndef forward(x, p):\n    return x\n", "star imports"),
    (HEADER + "torch.mean = None\ndef forward(x, p):\n    return x\n", "modify an imported module"),
    (HEADER + "PARAMS = {'g': {'init': 1.0}}\ndef forward(x, p):\n    return x\n", "unbounded"),
    (
        HEADER + "PARAMS = {'g': {'min': 0.0, 'max': 2.0, 'log': True}}\n"
        "def forward(x, p):\n    return x\n",
        "log=True needs min > 0",
    ),
    (
        HEADER + "PARAMS = {'g': {'init': 5.0, 'min': 0.0, 'max': 2.0}}\n"
        "def forward(x, p):\n    return x\n",
        "outside",
    ),
    (
        "import math\nPARAMS = {'g': {'min': 0.0, 'max': math.pi}}\ndef forward(x, p):\n"
        "    return x\n",
        "literal constant",
    ),
    (HEADER + "PARAMS = {}\nPARAMS['a'] = {}\ndef forward(x, p):\n    return x\n", "literal"),
    (HEADER, "def forward(x, p)"),
    ('PRIOR = "nonnegativ"\ndef forward(x, p):\n    return x\n', "PRIOR"),
    ('REPRESENTATION = "mlp"\ndef forward(x, p):\n    return x\n', "REPRESENTATION"),
    ("def forward(x, p)\n    return x\n", "syntax error"),
]


@pytest.mark.parametrize("source,match", BAD_SOURCES)
def test_validate_rejects_io_exec_and_unbounded_params(source, match):
    spec, errors = check_source(source)
    assert spec is None and errors
    assert any(match in e for e in errors), errors
    with pytest.raises(ModelValidationError) as info:
        validate(source)
    assert info.value.errors == errors


def test_nuisance_parameters_stay_in_their_box_and_receive_gradients():
    s = ParamSpec("sigma", init=1.5, min=0.3, max=6.0, log=True)
    for v in (0.31, 1.0, 5.9):
        assert abs(s.from_raw(s.to_raw(v)) - v) < 1e-6 * v
    assert s.at_bound(0.3001) == "min" and s.at_bound(1.0) is None
    # within 5 % of the bracket, in the transformed coordinate (log space for log parameters)
    g = ParamSpec("gain", init=1.0, min=0.1, max=10.0, log=True)
    assert g.at_bound(0.11) == "min" and g.at_bound(0.13) is None  # 2 % / 6 % of ln(100)
    o = ParamSpec("offset", init=0.0, min=-1.0, max=1.0)
    assert o.at_bound(0.92) == "max" and o.at_bound(0.85) is None and o.at_bound(-0.95) == "min"
    mod = load_module(EXAMPLE_SOURCE, filename="model_v1.py")  # the sandbox's loader
    nf = NuisanceForward(mod.forward, validate(EXAMPLE_SOURCE).params)
    with torch.no_grad():
        for raw in nf.raw.values():
            raw.fill_(40.0)  # far beyond the box in raw units
    est = nf.estimates()
    assert est["sigma_psf"] <= 6.0 + 1e-4 and est["offset"] <= 1.0 + 1e-6
    with torch.no_grad():
        nf.raw["sigma_psf"].zero_()
        nf.raw["offset"].zero_()
    y = nf(torch.rand(N, N))
    assert y.shape == (N, N)
    y.sum().backward()
    assert nf.raw["sigma_psf"].grad is not None and nf.raw["offset"].grad.abs() > 0
    # the runtime import guard backs up the static checks
    with pytest.raises(ImportError, match="not allowed"):
        load_module("import os\n", check=False)
    with pytest.raises(NameError):
        load_module("open('x')\n", check=False)


# =============================================================================================
# sandbox
# =============================================================================================
def test_sandbox_captures_errors_in_the_evidence(blur_task, tmp_path):
    _, task_dir = blur_task
    boom = HEADER + "def forward(x, p):\n    raise ValueError('boom from the model')\n"
    res = sandbox.run(boom, task_dir, tmp_path / "boom", timeout=120, model_id="v1", device="cpu")
    assert res.returncode == 0 and not res.ok and not res.timed_out
    p = res.packet
    assert not p.ok and "boom from the model" in p.error and "model_v1.py" in p.error
    assert p.score == math.inf and p.verdict.startswith("failed")
    shape = HEADER + "def forward(x, p):\n    return x[:8]\n"
    res = sandbox.run(shape, task_dir, tmp_path / "shape", timeout=120, device="cpu")
    assert res.returncode == 0 and not res.ok and "shape" in res.packet.error
    # an invalid file never starts a process
    res = sandbox.run("import os\n", task_dir, tmp_path / "invalid", timeout=120)
    assert res.returncode is None and "invalid model file" in res.error
    assert not (tmp_path / "invalid" / "stdout.txt").exists()
    env = sandbox.sandbox_env(tmp_path / "env")
    assert env["MPLBACKEND"] == "Agg" and "ANTHROPIC_API_KEY" not in env


def test_sandbox_wall_clock_timeout(blur_task, tmp_path):
    _, task_dir = blur_task
    hang = HEADER + "while True:\n    pass\ndef forward(x, p):\n    return x\n"
    res = sandbox.run(hang, task_dir, tmp_path / "hang", timeout=8, device="cpu")
    assert res.timed_out and not res.ok and "wall-clock limit" in res.error
    assert res.seconds < 30


# =============================================================================================
# evidence
# =============================================================================================
def test_evidence_statistics_white_versus_structured():
    yy, xx = np.meshgrid(np.arange(32), np.arange(32), indexing="ij")
    for seed in range(4):
        white = residual_stats(np.random.default_rng(seed).standard_normal((32, 32)))
        assert white.structure_score < 0.15 and abs(white.mean) < 0.2
        assert all(abs(v) < 0.15 for v in white.lag1_autocorr)
    rng = np.random.default_rng(0)
    smooth = 2.0 * (np.sin(yy / 4.0) + np.cos(xx / 5.0)) + rng.standard_normal((32, 32))
    s = residual_stats(smooth)
    assert s.structure_score > 0.5 and s.low_freq_excess > 0.3 and min(s.lag1_autocorr) > 0.5
    # edge-localized residual around a step in the prediction
    pred = (xx >= 16).astype(float)
    edge = rng.standard_normal((32, 32)) + 4.0 * np.exp(-((xx - 15.5) ** 2) / 2.0)
    assert residual_stats(edge, prediction=pred).edge_ratio > 3.0
    # gain error: residual proportional to the prediction; Poisson: magnitude grows with it
    level = 1.0 + 10.0 * rng.random((32, 32))
    gain = residual_stats(0.3 * level + 0.1 * rng.standard_normal((32, 32)), prediction=level)
    assert gain.corr_with_prediction > 0.9 and gain.by_prediction[-1]["mean"] > 1.0
    pois = residual_stats(np.sqrt(level) * rng.standard_normal((32, 32)), prediction=level)
    assert pois.variance_trend > 0.2
    # packets: white residual at the noise floor is accepted, structured is not
    hold = HoldoutSpec(fraction=0.1).mask((32, 32)).numpy()
    y = rng.standard_normal((32, 32))
    good = compute_evidence(
        model_id="v1",
        y=y,
        pred=np.zeros_like(y),
        observed=None,
        holdout=hold,
        sigma=1.0,
        sigma_source="known",
    )
    assert good.accepted and 0.8 < good.chi_holdout < 1.25 and good.n_holdout == int(hold.sum())
    assert good.score == pytest.approx(
        selection_score(good.chi_holdout, good.chi_fit, good.structure, 0)
    )
    bad = compute_evidence(
        model_id="v2",
        y=smooth,
        pred=np.zeros_like(y),
        observed=None,
        holdout=hold,
        sigma=1.0,
        sigma_source="estimated (laplacian)",
        n_params=2,
    )
    assert not bad.accepted and bad.score > good.score and "structured" in bad.verdict
    back = EvidencePacket.from_dict(json.loads(bad.to_json()))
    assert (
        back.score == pytest.approx(bad.score)
        and back.residual.lag1_autocorr == bad.residual.lag1_autocorr
    )
    hidden = set(bad.agent_view("misfit_only"))
    assert {"chi_fit", "params"} <= hidden
    assert not hidden & {"chi_holdout", "residual", "score", "accepted"}
    fail = EvidencePacket.failure("v3", "Traceback …\nValueError: boom")
    assert EvidencePacket.from_dict(fail.to_dict()).score == math.inf


def _packet(model_id, *, chi_fit, chi_holdout, structure, n_params=1):
    """A synthetic evidence packet with consistent score, acceptance and verdict."""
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
        params={"gain": 1.2},
        n_params=n_params,
        n_fit=230,
        n_holdout=26,
    )
    p.score = selection_score(chi_holdout, chi_fit, structure, n_params)
    p.accepted = is_accepted(chi_holdout, chi_fit, structure)
    p.verdict = make_verdict(p)
    return p


#: v1 is accepted with a higher score than v2 (structured residual); v2 has χ_fit = 1
FAKE_EXPERIMENTS = {
    "v1": {"chi_fit": 0.70, "chi_holdout": 1.05, "structure": 0.05, "seconds": 1.5},
    "v2": {"chi_fit": 1.00, "chi_holdout": 1.00, "structure": 0.16, "n_params": 0, "seconds": 2.5},
}


def test_best_model_rules_and_status_lines():
    v1 = _packet("v1", **{k: v for k, v in FAKE_EXPERIMENTS["v1"].items() if k != "seconds"})
    v2 = _packet("v2", **{k: v for k, v in FAKE_EXPERIMENTS["v2"].items() if k != "seconds"})
    v3 = EvidencePacket.failure("v3", "boom")
    assert v1.accepted and not v2.accepted and v2.score < v1.score
    best, rule = best_packet([v1, v2, v3])  # full evidence: accepted models first
    assert best is v1 and rule == "lowest score among the accepted models"
    assert [p.model_id for p in rank_packets([v3, v2, v1])] == ["v1", "v2", "v3"]
    best, rule = best_packet([v2, v3])
    assert best is v2 and rule.startswith("lowest score (no model is accepted")
    best, rule = best_packet([v1, v2, v3], "misfit_only")  # χ_fit closest to 1
    assert best is v2 and "χ_fit" in rule
    assert best_packet([v3]) == (None, "no successful experiment yet")
    line = status_line(2, 6, "v1", v1.score, True, rule="lowest score among the accepted models")
    assert "best so far: v1 (score 0.094, accepted; rule: lowest score" in line
    line = status_line(2, 6, "v2", None, None, chi_fit=1.0, rule="χ_fit closest to 1")
    assert "best so far: v2 (χ_fit 1.000; rule" in line and "score" not in line


def test_multi_frame_statistics_and_panels(tmp_path):
    rng = np.random.default_rng(0)
    y = np.stack([k + 0.1 * rng.standard_normal((16, 16)) for k in range(5)])
    frames = data_summary(y)["frames"]
    assert frames["axis"] == 0 and frames["n"] == 5
    assert [round(m) for m in frames["mean"]] == [0, 1, 2, 3, 4]
    assert all(0.05 < s < 0.2 for s in frames["std"]) and frames["min"][2] < 2 < frames["max"][2]
    assert "frames" not in data_summary(y[0])
    pytest.importorskip("matplotlib")
    from matplotlib.image import imread

    one = plot_panel(tmp_path / "one.png", y[0], y[0], y[0], y[0])
    rows = plot_panel(tmp_path / "rows.png", y, y, y, y[0])  # slices 0, 2 and 4 as rows
    assert imread(rows).shape[0] > 2 * imread(one).shape[0]
    assert Path(plot_data(tmp_path / "data", y, None)["data_image"]).is_file()


def test_poisson_noise_floor_stop_and_fit_curve(tmp_path):
    from nefi.scientist.evidence import _log_axis_curve
    from nefi.scientist.runner import poisson_deviance, run_job

    g = torch.Generator().manual_seed(0)
    lam = torch.full((64, 64), 8.0)
    assert 0.9 < poisson_deviance(torch.poisson(lam, generator=g), lam) < 1.1
    # a negative likelihood still draws on a log axis (shifted, and labelled so)
    curve, label, floor = _log_axis_curve([-5.0, -6.0, -6.5], None, "data loss")
    assert (curve > 0).all() and "minimum" in label and floor is None
    assert _log_axis_curve([3.0, 1.2], 1.0, "deviance")[1:] == ("deviance", 1.0)
    # counts through an identity forward: the fit stops at the Poisson noise floor
    y = torch.poisson(torch.full((N, N), 6.0), generator=g)
    task_dir = Task(name="counts", brief="b", shape=(N, N), data=TaskData(y), budget=300).save(
        tmp_path / "counts"
    )
    work = tmp_path / "exp"
    work.mkdir()
    (work / "model.py").write_text(
        '"""Counts."""\nimport torch\nPRIOR = "nonnegative"\nNOISE = "poisson"\n'
        'REPRESENTATION = "grid"\n\n\ndef forward(x, p):\n    return x\n'
    )
    job = sandbox.Job(model_id="v1", task_dir=str(task_dir), device="cpu")
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        packet = run_job(work, job)
    finally:
        torch.use_deterministic_algorithms(deterministic)
    assert packet.ok and packet.run.stop == ["discrepancy"] and packet.run.steps < 300
    assert "Poisson discrepancy stop" in packet.run.decisions["curriculum"]
    assert packet.noise_model == "poisson" and "fit_curve" in packet.figures


# =============================================================================================
# tasks
# =============================================================================================
def test_task_round_trip_keeps_the_hidden_truth_separate(tmp_path, blur_task):
    task, task_dir = blur_task
    names = sorted(p.name for p in task_dir.iterdir())
    assert names == ["data.npz", "hidden.npz", "hidden.yaml", "task.yaml"]
    assert "Gaussian PSF" not in (task_dir / "task.yaml").read_text()
    public = Task.load(task_dir, hidden=False)
    assert public.hidden is None and public.name == "blur16" and public.budget == 300
    assert torch.equal(public.data.y, task.data.y)
    full = Task.load(task_dir)
    assert torch.equal(full.hidden.field(), task.hidden.field())
    assert full.hidden.params == {"sigma_psf": 1.2} and full.hidden.oracle_source == REVISED_MODEL
    assert full.hidden.rubric == {"sigma_psf": {"rel_tol": 0.25}}
    full.public().save(tmp_path / "public")
    assert sorted(p.name for p in (tmp_path / "public").iterdir()) == ["data.npz", "task.yaml"]
    # complex data, a mask, constants and slice hold-out survive a round trip
    y = torch.randn(10, 12, dtype=torch.complex64)
    mask = torch.ones(10, 12)
    mask[:, ::3] = 0
    t = Task(
        name="cplx",
        brief="b",
        shape=(8, 8),
        data=TaskData(y, mask, 0.05, {"wavelength_nm": 532.0}),
        holdout=HoldoutSpec(kind="slices", axis=0, every=4),
        extent=((0.0, 1.0), (0.0, 2.0)),
    )
    t2 = Task.load(t.save(tmp_path / "cplx"))
    assert torch.equal(t2.data.y, y) and torch.equal(t2.data.mask, mask)
    assert t2.data.known == {"wavelength_nm": 532.0} and t2.extent == ((0.0, 1.0), (0.0, 2.0))
    hold = t2.holdout_mask()
    assert torch.equal(hold, t.holdout_mask()) and not (hold & ~t2.observed_mask()).any()
    assert hold[2].any() and not hold[0].any()


# =============================================================================================
# the loop, sessions, command line
# =============================================================================================
def test_loop_end_to_end_with_mock_backend(blur_task, tmp_path, monkeypatch):
    task, _ = blur_task
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-a-real-key")
    run = tmp_path / "run"
    cfg = ScientistConfig(max_rounds=3, run_dir=str(run), device="cpu")
    outcome = Scientist(task, MockBackend(), cfg).run()
    assert outcome.stop_reason == "finished" and outcome.driver == "api"
    assert outcome.agent_model == "mock"
    assert outcome.rounds == 2 and [p.model_id for p in outcome.packets] == ["v1", "v2"]
    lit, rev = outcome.packets
    assert lit.ok and rev.ok and rev.score < lit.score and rev.chi_holdout < lit.chi_holdout
    assert outcome.best_model_id == "v2" and outcome.finish["model_id"] == "v2"
    assert (
        0.6 < rev.params["sigma_psf"] < 1.8 and "sigma_psf" in outcome.finish["discovered_physics"]
    )
    for rel in (
        "notebook.md",
        "transcript.jsonl",
        "outcome.json",
        "session.json",
        "PROTOCOL.md",
        "models/v1.py",
        "evidence/v2.json",
        "figures/v2_panel.png",
        "task/task.yaml",
    ):
        assert (run / rel).is_file(), rel
    assert not any((run / "task").glob("hidden*"))
    assert outcome.best_recon.is_file()
    with np.load(outcome.best_recon) as z:
        assert z["field"].shape == (N, N) and z["prediction"].shape == (N, N)
    again = Outcome.load(run)
    assert again.best_model_id == "v2" and again.packets[1].score == pytest.approx(rev.score)
    notebook = (run / "notebook.md").read_text()
    assert "## Hypothesis v2" in notebook and "## Outcome" in notebook
    for name in ("transcript.jsonl", "notebook.md", "outcome.json", "session.json"):
        assert "sk-test-not-a-real-key" not in (run / name).read_text()
    replay = ReplayBackend(run / "transcript.jsonl")
    assert len(replay.responses) == outcome.usage.requests == 7
    assert replay.responses[1].tool_calls[0].name == "propose_model"


def test_session_round_trip_through_the_command_line(blur_task, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NEFI_CLI", "argparse")
    _, task_dir = blur_task
    run = tmp_path / "agent-run"

    def cli(*args):
        code = main([str(a) for a in args])
        return code, capsys.readouterr().out

    init = ("scientist-session-init", task_dir, "--out", run, "--rounds", 2, "--budget", 200)
    code, out = cli(*init, "--agent-model", "my-agent")
    assert code == 0 and json.loads(out)["status"] == "created"
    assert sorted(p.name for p in (run / "task").iterdir()) == ["data.npz", "task.yaml"]
    assert (task_dir / "hidden.npz").exists() and (run / "PROTOCOL.md").is_file()
    code, out = cli(*init)
    assert code == 0 and json.loads(out)["status"] == "exists"
    assert cli(*init, "--agent-model", "another-agent")[0] == 2
    code, out = cli("scientist-session-inspect", run)
    info = json.loads(out)
    assert code == 0 and info["noise"]["estimated_sigma"] > 0 and info["data"]["shape"] == [N, N]
    draft = run / "drafts" / "blur.py"
    draft.write_text(REVISED_MODEL)
    code, out = cli("scientist-session-propose", run, draft, "--note", "blur, gain and offset")
    assert code == 0 and json.loads(out)["model_id"] == "v1"
    code, out = cli("scientist-session-propose", run, draft)
    assert code == 0 and json.loads(out)["model_id"] == "v1" and "identical" in out
    bad = run / "drafts" / "bad.py"
    bad.write_text("import os\n")
    code, out = cli("scientist-session-propose", run, bad)
    assert code == 1 and json.loads(out)["errors"]
    code, out = cli("scientist-session-experiment", run, "v1")
    ev = json.loads(out)
    assert code == 0 and ev["ok"] and ev["chi_fit"] > 0 and "status" in ev
    assert ev["figures"] and all(Path(p).is_file() for p in ev["figures"].values())
    code, out = cli("scientist-session-experiment", run, "v1")
    assert code == 0 and "already run" in out
    code, out = cli("scientist-session-experiment", run, "v7")
    assert code == 2
    code, out = cli("scientist-session-compare", run)
    assert code == 0 and json.loads(out.split("\n\n")[0])["best"] == "v1" and "| model_id" in out
    code, out = cli("scientist-session-finish", run, "v1", "--summary", "s", "--physics", "PSF")
    assert code == 0 and json.loads(out)["best_model_id"] == "v1"
    outcome = Outcome.load(run / "outcome.json")
    assert outcome.driver == "external" and outcome.finish["discovered_physics"] == "PSF"
    assert json.loads((run / "outcome.json").read_text())["agent_model"] == "my-agent"
    assert (run / "notebook.md").is_file() and "## Outcome" in (run / "notebook.md").read_text()
    code, _ = cli("scientist-session-finish", run, "v1", "--summary", "s", "--physics", "PSF")
    assert code == 0  # idempotent
    code, _ = cli("scientist-session-propose", run, draft)
    assert code == 2  # closed


def _fake_sandbox(calls):
    """``sandbox.run`` stand-in: placeholder figures and the packets of FAKE_EXPERIMENTS."""

    def run(model_source, task_dir, workdir, timeout=900.0, *, model_id="model", **kw):
        calls.append({"model_id": model_id, "timeout": timeout})
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        for name in sandbox.FIGURE_FILES.values():
            (workdir / name).write_bytes(b"png")
        spec = dict(FAKE_EXPERIMENTS[model_id])
        seconds = spec.pop("seconds")
        p = _packet(model_id, **spec)
        p.figures = dict(sandbox.FIGURE_FILES)
        return sandbox.SandboxResult(workdir, model_id, 0, False, seconds, p.to_dict())

    return run


def _session_with_two_experiments(task_dir, run, monkeypatch, capsys, *init_args):
    import nefi.scientist.session as session_mod

    calls: list[dict] = []
    monkeypatch.setattr(session_mod, "sandbox_run", _fake_sandbox(calls))
    monkeypatch.setenv("NEFI_CLI", "argparse")

    def cli(*args):
        code = main([str(a) for a in args])
        return code, capsys.readouterr().out

    assert cli("scientist-session-init", task_dir, "--out", run, "--rounds", 3, *init_args)[0] == 0
    printed = [cli("scientist-session-inspect", run)[1]]
    for name, src in (("literal.py", LITERAL_MODEL), ("blur.py", REVISED_MODEL)):
        (run / "drafts" / name).write_text(src)
        assert cli("scientist-session-propose", run, run / "drafts" / name)[0] == 0
    printed.append(cli("scientist-session-experiment", run, "v1", "--timeout", 5000)[1])
    printed.append(cli("scientist-session-experiment", run, "v2")[1])
    printed.append(cli("scientist-session-compare", run)[1])
    code, out = cli("scientist-session-finish", run, "v2", "--summary", "s", "--physics", "p")
    assert code == 0
    printed.append(out)
    return printed, calls


def test_misfit_only_session_reveals_no_withheld_evidence(blur_task, tmp_path, monkeypatch, capsys):
    _, task_dir = blur_task
    run = tmp_path / "misfit"
    printed, calls = _session_with_two_experiments(
        task_dir,
        run,
        monkeypatch,
        capsys,
        "--evidence",
        "misfit_only",
        "--no-images",
        "--timeout",
        300,
    )
    assert [c["timeout"] for c in calls] == [300.0, 300.0]  # --timeout only lowers the limit
    *_, experiment, _, compare, finish = printed
    assert '"panel_misfit"' in experiment and "best so far: v1 (χ_fit 0.700" in experiment
    assert json.loads(compare.split("\n\n")[0])["best"] == "v2"  # χ_fit closest to 1
    summary = json.loads(finish)
    assert summary["best_model_id"] == "v2" and "χ_fit" in summary["best_rule"]
    assert summary["chosen_model_id"] == "v2" and summary["chi_fit"] == 1.0
    assert summary["active_seconds"] == pytest.approx(4.0) and summary["agent_seconds"] >= 0
    records = {
        "notebook": (run / "notebook.md").read_text(),
        "transcript": (run / "transcript.jsonl").read_text(),
        "session": (run / "session.json").read_text(),
    }
    for where, text in [*(("output", t) for t in printed), *records.items()]:
        for word in ("chi_holdout", "χ_holdout", "structure_score", "score", "accepted"):
            assert word not in text, (where, word)
        for name in ("v1_panel.png", "residual_spectrum", "fit_curve"):
            assert name not in text, (where, name)
    for text in printed[1:]:  # inspect reports the structure of the data, not of a residual
        assert '"structure"' not in text
    assert sorted(p.name for p in (run / "figures").iterdir()) == [
        "data_histogram.png",
        "data_image.png",
        "data_spectrum.png",
        "v1_panel_misfit.png",
        "v2_panel_misfit.png",
    ]
    full = sorted(p.name for p in (run / "evidence" / "figures_full").iterdir())
    assert full == [
        f"{m}_{f}.png" for m in ("v1", "v2") for f in ("fit_curve", "panel", "residual_spectrum")
    ]
    # the full evidence is still stored for the benchmark
    assert json.loads((run / "evidence" / "v1.json").read_text())["chi_holdout"] == 1.05
    outcome = Outcome.load(run)
    assert outcome.best_model_id == "v1" and outcome.accepted  # the full rule: accepted first
    assert outcome.active_seconds == pytest.approx(4.0) and outcome.agent_seconds is not None
    protocol = (run / "PROTOCOL.md").read_text()
    assert (
        "300 s" in protocol and "Figures: off" in protocol and "do not read `evidence/`" in protocol
    )
    assert "may be wrong" in protocol and "Module-level code runs once" in protocol
    # outcomes written before the timing fields recover them from the run directory
    raw = json.loads((run / "outcome.json").read_text())
    del raw["active_seconds"], raw["agent_seconds"]
    old = Outcome.from_dict(raw, run)
    assert old.active_seconds == pytest.approx(4.0) and old.agent_seconds is not None


def test_full_evidence_best_model_prefers_accepted_models(blur_task, tmp_path, monkeypatch, capsys):
    _, task_dir = blur_task
    run = tmp_path / "full"
    printed, _ = _session_with_two_experiments(task_dir, run, monkeypatch, capsys)
    _, _, experiment, compare, finish = printed
    status = json.loads(experiment)["status"]  # after v2, which scores lower but is not accepted
    assert "best so far: v1 (score 0.094, accepted; rule: lowest score among the accepted" in status
    compare = json.loads(compare.split("\n\n")[0])
    assert compare["best"] == "v1" and [r["model_id"] for r in compare["models"]] == ["v1", "v2"]
    assert json.loads(finish)["best_model_id"] == "v1" and json.loads(finish)["accepted"]
    assert (run / "figures" / "v1_panel.png").is_file()
    assert "Figures: on" in (run / "PROTOCOL.md").read_text()
    s = Session.open(run)
    assert s.best_id() == "v1" and s.best_model() == (
        "v1",
        "lowest score among the accepted models",
    )
    with pytest.raises(Exception, match="closed"):
        s.propose(LITERAL_MODEL)
    assert SessionConfig.from_dict(s.state["config"]).evidence == "full"


def test_scientist_run_command_with_the_mock_agent(blur_task, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NEFI_CLI", "argparse")
    _, task_dir = blur_task
    run = tmp_path / "cli-run"
    args = ["scientist-run", str(task_dir), "--mock", "--rounds", "1", "--run-dir", str(run)]
    assert main(args + ["--budget", "150", "--device", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "stop rounds" in out and "best: v1" in out
    outcome = Outcome.load(run)
    assert outcome.stop_reason == "rounds" and outcome.rounds == 1 and outcome.finish is not None


# =============================================================================================
# language-model backends (no network)
# =============================================================================================
class _Overloaded(Exception):
    status_code = 529


class _FakeStream:
    def __init__(self, client, kw):
        self.client, self.kw = client, kw

    def __enter__(self):
        self.client.requests.append(self.kw)
        if self.client.failures:
            self.client.failures -= 1
            raise _Overloaded("overloaded")
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        blocks = [
            SimpleNamespace(
                model_dump=lambda **k: {"type": "thinking", "thinking": "plan", "signature": "sig"}
            ),
            SimpleNamespace(
                model_dump=lambda **k: {"type": "text", "text": "Test the literal model."}
            ),
            SimpleNamespace(
                model_dump=lambda **k: {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "propose_model",
                    "input": {"source": "x"},
                }
            ),
        ]
        usage = SimpleNamespace(
            input_tokens=1000,
            output_tokens=500,
            cache_read_input_tokens=4000,
            cache_creation_input_tokens=0,
            iterations=None,
        )
        return SimpleNamespace(
            content=blocks,
            usage=usage,
            model="claude-opus-5-5",
            stop_reason="tool_use",
            stop_details=None,
            _request_id="req_1",
        )


class _FakeClient:
    def __init__(self, failures=0):
        self.requests, self.failures = [], failures
        self.messages = SimpleNamespace(stream=lambda **kw: _FakeStream(self, kw))
        self.beta = SimpleNamespace(
            messages=SimpleNamespace(stream=lambda **kw: _FakeStream(self, kw))
        )


def test_anthropic_backend_requests_retries_and_parsing(monkeypatch):
    monkeypatch.setattr("nefi.scientist.llm.time.sleep", lambda s: None)
    monkeypatch.setitem(PRICES_PER_MTOK, "claude-opus-5-5", (4.0, 20.0, 5.0, 0.2))
    client = _FakeClient(failures=1)
    backend = AnthropicBackend("claude-opus-5-5", client=client, fallbacks="default")
    tools = [{"name": "inspect_data", "description": "d", "input_schema": {"type": "object"}}]
    c = backend.complete(
        system="SYSTEM", messages=[{"role": "user", "content": "hi"}], tools=tools, max_tokens=2048
    )
    assert len(client.requests) == 2  # one retry after the overloaded error
    kw = client.requests[-1]
    assert kw["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert kw["cache_control"] == {"type": "ephemeral"} and kw["tools"] == tools
    assert kw["output_config"] == {"effort": "high"}
    assert kw["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert kw["betas"] == [FALLBACK_BETA] and kw["fallbacks"] == "default"
    assert "temperature" not in kw and "extra_body" not in kw and kw["model"] == "claude-opus-5-5"
    assert [t.name for t in c.tool_calls] == ["propose_model"] and c.thinking == "plan"
    assert c.text == "Test the literal model." and c.content[0]["signature"] == "sig"
    assert c.usage.cache_read_input_tokens == 4000
    assert c.usage.cost_usd == pytest.approx((1000 * 4 + 500 * 20 + 4000 * 0.2) / 1e6)
    # a declined attempt before a fallback boundary is neither echoed nor executed
    c = completion_from_blocks(
        [
            {"type": "thinking", "thinking": "", "signature": "a"},
            {"type": "tool_use", "id": "t0", "name": "finish", "input": {}},
            {"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}},
            {"type": "text", "text": "continuing"},
            {"type": "tool_use", "id": "t1", "name": "inspect_data", "input": {}},
        ]
    )
    assert [t.id for t in c.tool_calls] == ["t1"]
    assert [b["type"] for b in c.content] == ["text", "tool_use"]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicBackend("claude-opus-5-5")


def test_image_blocks_are_downscaled():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 3), dpi=100)
    fig.add_subplot().plot([0, 1], [0, 1])
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "wide.png"
        p.write_bytes(buf.getvalue())
        block = image_block(p)
    data = base64.b64decode(block["source"]["data"])
    assert block["source"]["media_type"] == "image/png"
    assert int.from_bytes(data[16:20], "big") <= 768
