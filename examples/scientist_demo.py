"""nefi.scientist: an agent discovers what a fluorescence camera does to the emission.

The brief of this synthetic task says that pixel values are proportional to the emission. The
data were simulated differently: on a grid twice as fine, through a Gaussian point-spread
function (σ = 1.8 px of the camera grid) and with a dark offset (0.05), then binned to the camera
grid and noised (σ = 0.01). Neither mechanism is in the brief.

The agent — a scripted mock, or a language model through the Anthropic API — proposes forward
models as code, nefi inverts each one with part of the pixels held out, and the evidence packet
says where the physics is missing. The run directory keeps the lab notebook, the transcript,
every model file, the evidence and the figures.

Run::

    python examples/scientist_demo.py --mock                     # no API key needed
    python examples/scientist_demo.py --model claude-opus-5-5    # needs ANTHROPIC_API_KEY

Options: ``--size 48 --budget default --rounds 6 --out runs/scientist``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

from nefi.metrics import psnr
from nefi.scientist import HiddenTruth, MockBackend, Scientist, ScientistConfig, Task, TaskData
from nefi.scientist.llm import REVISED_MODEL, AnthropicBackend


def emission(n: int) -> torch.Tensor:
    """Two cells and a bright vesicle on a dark background (the unknown)."""
    u = (torch.arange(n) + 0.5) / n
    yy, xx = torch.meshgrid(u, u, indexing="ij")
    img = 0.8 * (((xx - 0.35) ** 2 + (yy - 0.4) ** 2) < 0.18**2).float()
    img += 0.5 * (((xx - 0.7).abs() < 0.12) & ((yy - 0.65).abs() < 0.2)).float()
    img += 0.9 * (((xx - 0.72) ** 2 + (yy - 0.22) ** 2) < 0.05**2).float()
    return img


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = int(math.ceil(4 * sigma))
    r = torch.arange(-radius, radius + 1, dtype=x.dtype)
    k = torch.exp(-0.5 * (r / sigma) ** 2)
    k = k / k.sum()
    y = torch.nn.functional.conv2d(x[None, None], k.view(1, 1, -1, 1), padding=(radius, 0))
    return torch.nn.functional.conv2d(y, k.view(1, 1, 1, -1), padding=(0, radius))[0, 0]


def make_task(n: int = 48, seed: int = 0) -> Task:
    """The camera task: simulated at 2× resolution (an independent discretization), binned."""
    fine = emission(2 * n)
    blurred = gaussian_blur(fine, sigma=2 * 1.8) + 0.05
    camera = torch.nn.functional.avg_pool2d(blurred[None, None], 2)[0, 0]
    g = torch.Generator().manual_seed(seed)
    y = camera + 0.01 * torch.randn(n, n, generator=g)
    gt = torch.nn.functional.avg_pool2d(fine[None, None], 2)[0, 0]
    return Task(
        name="camera_demo",
        brief=(
            "Widefield fluorescence microscope with a scientific camera. The unknown is the "
            "emission density in the focal plane; pixel values are proportional to the emission. "
            "The specimen is a few cells with sharp boundaries on a dark background."
        ),
        shape=(n, n),
        data=TaskData(y, known={"pixel_size_um": 0.65}),
        hidden=HiddenTruth(
            gt=gt,
            mechanism="Gaussian point-spread function and a dark offset",
            params={"sigma_psf": 1.8, "offset": 0.05},
            oracle_source=REVISED_MODEL,
        ),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mock", action="store_true", help="scripted agent (no API key)")
    ap.add_argument("--model", default="claude-opus-5-5", help="language model of the agent")
    ap.add_argument("--size", type=int, default=48, help="camera grid size")
    ap.add_argument("--budget", default="default", help="nefi budget per experiment")
    ap.add_argument("--rounds", type=int, default=6, help="experiments allowed")
    ap.add_argument("--out", default="runs/scientist", help="root of the run directories")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = ap.parse_args()

    task = make_task(args.size)
    task.save(Path(args.out) / "tasks" / task.name)  # task.yaml, data.npz, hidden.* (separate)
    backend = MockBackend() if args.mock else AnthropicBackend(args.model)
    budget = int(args.budget) if args.budget.isdigit() else args.budget
    config = ScientistConfig(
        model=args.model,
        max_rounds=args.rounds,
        budget=budget,
        device=args.device,
        out=args.out,
    )
    outcome = Scientist(task, backend, config).run()

    gt = task.hidden.field()
    print(f"\n{task.name}: {outcome.rounds} experiments, stop: {outcome.stop_reason}")
    print(
        f"{'model':6} {'chi_fit':>8} {'chi_hold':>9} {'struct':>7} {'score':>7}  acc  PSNR vs truth"
    )
    for p in outcome.packets:
        if not p.ok:
            print(f"{p.model_id:6} failed: {p.verdict[:70]}")
            continue
        with np.load(outcome.path(p.recon)) as z:
            quality = psnr(torch.from_numpy(z["field"]), gt)
        print(
            f"{p.model_id:6} {p.chi_fit:8.2f} {p.chi_holdout:9.2f} {p.structure:7.2f} "
            f"{p.score:7.3f}  {'yes' if p.accepted else ' no'}  {quality:5.1f} dB"
        )
    best = outcome.best_evidence
    if best is not None:
        truth = task.hidden.params
        est = ", ".join(
            f"{k} = {v:.3g}" + (f" (true {truth[k]})" if k in truth else "")
            for k, v in best.params.items()
        )
        print(f"best model {outcome.best_model_id}: {est or 'no nuisance parameters'}")
    if outcome.finish:
        print(f"discovered physics: {outcome.finish['discovered_physics']}")
    u = outcome.usage
    print(f"language model: {u.requests} requests, {u.total_tokens} tokens, ≈ ${u.cost_usd:.2f}")
    print(f"lab notebook: {outcome.notebook_path}")


if __name__ == "__main__":
    main()
