"""Candidate instrument facts of the real tasks, checked on the recordings themselves.

Agents of the pilot campaigns reported properties of the real instruments; this module checks
them reproducibly on the raw data under ``$NEFI_DATA`` and prints markdown tables:

* :func:`walnut_open_beam` — the walnut scanner's open-beam level per projection (the mean of
  the outer detector pixels at both ends, which see air) in the 120- and the 1200-projection
  scan and in the transfer test's 120 views of the latter: its range over the scan, the
  per-projection noise and the steps between consecutive projections beyond the noise;
* :func:`pvc_first_frame` — the first frames after the flash in every PVC-Infrared sequence
  (sound plate in the task's window): the ratio of the first to the second camera frame, the
  semi-infinite cooling law ``A (t + d)^-1/2`` fitted early (0.1–1 s) and late (1–10 s) and the
  first frame against both, the cooling from 1 to 20 s (the plate) and the flash amplitude and
  ambient level (per recording);
* :func:`lotus_scatter` — whether a scatter kernel improves the prediction of the 240 lotus
  projections the task never uses: the reference model with and without a wide detector kernel,
  both fitted on the task's views and evaluated with the transfer test's ``predict`` mode.

::

    python -m nefi.scientist.bench.facts --out runs/facts            # all three (GPU for lotus)
    python -m nefi.scientist.bench.facts --out runs/facts --skip lotus
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import string
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ...bench.report import markdown_table

#: the fit windows (seconds after the first post-flash frame) of the semi-infinite law
PVC_FIT_EARLY_S: tuple[float, float] = (0.1, 1.0)
PVC_FIT_LATE_S: tuple[float, float] = (1.0, 10.0)
#: pixels around a dataset defect left out of the sound plate (camera pixels)
PVC_SOUND_MARGIN = 8
#: a step between consecutive projections counts when it exceeds this many robust σ
STEP_SIGMA = 5.0


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "—"
    if isinstance(v, int | np.integer):
        return str(int(v))
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    return "—" if not math.isfinite(x) else f"{x:.{digits}g}"


# =============================================================================================
# walnut: open-beam level per projection
# =============================================================================================
def open_beam_levels(raw: np.ndarray, edge_px: int) -> np.ndarray:
    """Per projection, the mean of the ``edge_px`` outer detector pixels at both ends of a
    ``(pixels, views)`` scan (the walnut's open-beam bins: 4 bins of 14 pixels)."""
    r = np.asarray(raw, dtype=np.float64)
    return 0.5 * (r[:edge_px].mean(0) + r[-edge_px:].mean(0))


def drift_facts(levels: np.ndarray, step_deg: float, start_deg: float = 0.0) -> dict[str, Any]:
    """Range, noise and steps of a per-projection level.

    The noise is the robust σ of the changes between consecutive projections (1.4826 × their
    median absolute deviation) over √2; a step is a change beyond :data:`STEP_SIGMA` robust σ
    from the median change. Angles are scanner angles (``start_deg + k · step_deg``).
    """
    lev = np.asarray(levels, dtype=np.float64)
    rel = lev / lev.mean() - 1.0
    d = np.diff(rel)
    med = float(np.median(d))
    sd = 1.4826 * float(np.median(np.abs(d - med))) or 1e-12
    z = (d - med) / sd
    order = np.argsort(-np.abs(z))
    j = int(order[0])
    steps = [
        {
            "between": [int(i), int(i) + 1],
            "angle_deg": start_deg + (int(i) + 1) * step_deg,
            "pct": 100.0 * float(d[i]),
            "sigma": float(z[i]),
        }
        for i in order
        if abs(z[i]) > STEP_SIGMA
    ]
    return {
        "views": int(lev.size),
        "step_deg": float(step_deg),
        "level_mean": float(lev.mean()),
        "level_min_pct": 100.0 * float(rel.min()),
        "level_max_pct": 100.0 * float(rel.max()),
        "first_to_last_pct": 100.0 * float(lev[-1] / lev[0] - 1.0),
        "level_noise_pct": 100.0 * sd / math.sqrt(2.0),
        "largest_step_pct": 100.0 * float(d[j]),
        "largest_step_sigma": float(z[j]),
        "largest_step_between": [j, j + 1],
        "largest_step_angle_deg": start_deg + (j + 1) * step_deg,
        "steps": steps[:5],
        "n_steps": len(steps),
    }


def walnut_open_beam(root: str | Path | None = None) -> list[dict[str, Any]]:
    """Open-beam drift of the walnut scanner in its two scans and in the transfer test's view
    subset of the dense scan."""
    from .tasks import REAL_CT, REAL_SECOND, load_walnut, load_walnut_dense

    c = REAL_CT["walnut"]
    edge = int(c["open_bins"]) * int(c["bin"])
    raw120, _ = load_walnut(root)
    raw1200, _ = load_walnut_dense(root)
    s = REAL_SECOND["walnut"]
    k, j0 = int(s["stride"]), int(s["start"])
    full = raw1200.shape[1]
    scans = (
        ("sinogram120 (the task)", raw120, 360.0 / raw120.shape[1], 0.0),
        ("sinogram1200 (the second scan)", raw1200, 360.0 / full, 0.0),
        (
            f"sinogram1200, views {j0}::{k} (the transfer recording)",
            raw1200[:, j0::k],
            360.0 / full * k,
            360.0 / full * j0,
        ),
    )
    rows = []
    for name, raw, step, start_deg in scans:
        row: dict[str, Any] = {"scan": name, "edge_pixels": edge}
        row.update(drift_facts(open_beam_levels(raw, edge), step, start_deg))
        rows.append(row)
    return rows


def walnut_table(rows: Sequence[dict[str, Any]]) -> str:
    headers = [
        "scan",
        "views",
        "open-beam level (counts)",
        "range over the scan",
        "first → last",
        "noise per projection",
        "largest step (between projections, scanner angle)",
        f"steps > {STEP_SIGMA:g} σ",
    ]
    body = []
    for r in rows:
        a, b = r["largest_step_between"]
        body.append(
            [
                r["scan"],
                r["views"],
                f"{r['level_mean']:.1f}",
                f"{r['level_min_pct']:+.2f} … {r['level_max_pct']:+.2f} %",
                f"{r['first_to_last_pct']:+.2f} %",
                f"{r['level_noise_pct']:.3f} %",
                f"{r['largest_step_pct']:+.2f} % ({r['largest_step_sigma']:+.1f} σ) at {a}→{b} "
                f"({r['largest_step_angle_deg']:.1f}°)",
                r["n_steps"],
            ]
        )
    return markdown_table(headers, body)


# =============================================================================================
# PVC: the first frames after the flash
# =============================================================================================
def semi_infinite_fit(t: np.ndarray, rise: np.ndarray) -> tuple[float, float, float]:
    """``rise ≈ A (t + d)^-1/2``: the delay ``d`` on a 1-ms grid in [0, 1] s, ``A`` by least
    squares; returns ``(A, d, rms relative misfit)``."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(rise, dtype=np.float64)
    best = (math.nan, math.nan, math.inf)
    for d in np.arange(0.0, 1.0005, 0.001):
        g = (t + d) ** -0.5
        a = float(g @ y / (g @ g))
        err = float(np.sqrt(np.mean(((a * g - y) / y) ** 2)))
        if err < best[2]:
            best = (a, float(d), err)
    return best


def pvc_sequences(root: str | Path | None = None) -> list[str]:
    """The PVC-Infrared sequences under ``root`` (default ``$NEFI_DATA/pvc/irtpvc``)."""
    from .tasks import REAL_PVC, data_root

    base = Path(root) if root is not None else data_root(*REAL_PVC["path"])
    return sorted(p.stem for p in base.glob("Z_*.mat") if (base / f"{p.stem}_mask.png").is_file())


def pvc_first_frame(
    root: str | Path | None = None, sequences: Sequence[str] | None = None
) -> list[dict[str, Any]]:
    """The first frames after the flash on the sound plate of every sequence (the task's
    window, pixels farther than :data:`PVC_SOUND_MARGIN` from a dataset defect)."""
    import torch
    from scipy import ndimage

    from .tasks import REAL_PVC, load_pvc_sequence

    r0, c0, side = (int(v) for v in REAL_PVC["crop"])
    rows = []
    for seq in sequences or pvc_sequences(root):
        frames, fs, mask = load_pvc_sequence(seq, root)
        win = frames[:, r0 : r0 + side, c0 : c0 + side].double()
        level = win.mean(dim=(1, 2))
        flash = int(torch.argmax(level[1:] - level[:-1])) + 1
        m = np.asarray(mask, dtype=bool)[r0 : r0 + side, c0 : c0 + side]
        sound = torch.as_tensor(~ndimage.binary_dilation(m, iterations=PVC_SOUND_MARGIN))
        trace = win[:, sound].mean(dim=1).numpy()
        ambient = float(trace[: max(flash - 1, 1)].mean())
        rise = trace - ambient
        t = (np.arange(rise.size) - flash) / float(fs)
        row: dict[str, Any] = {
            "sequence": seq,
            "flash_frame": flash,
            "ambient": ambient,
            "rise_0": float(rise[flash]),
            "rise_1s": float(rise[flash + int(round(fs))]),
            "r01": float(rise[flash] / rise[flash + 1]),
            "cooling_20s_over_1s": float(
                rise[flash + int(round(20 * fs))] / rise[flash + int(round(fs))]
            ),
            "defects_in_window": int(ndimage.label(m)[1]),
        }
        for tag, (lo, hi) in (("early", PVC_FIT_EARLY_S), ("late", PVC_FIT_LATE_S)):
            sel = (t >= lo - 1e-9) & (t <= hi + 1e-9)
            a, d, err = semi_infinite_fit(t[sel], rise[sel])
            row[f"delay_{tag}"] = d
            row[f"misfit_{tag}"] = err
            row[f"frame0_over_law_{tag}"] = float(rise[flash] / (a * d**-0.5)) if d > 0 else None
            row[f"frame1_over_law_{tag}"] = float(
                rise[flash + 1] / (a * (t[flash + 1] + d) ** -0.5)
            )
        rows.append(row)
    return rows


_PVC_COLS = (
    ("ambient", "ambient (counts)", 5),
    ("rise_1s", "rise at 1 s", 4),
    ("r01", "frame 0 / frame 1", 4),
    ("delay_early", "d, 0.1–1 s fit (s)", 3),
    ("frame0_over_law_early", "frame 0 / law (0.1–1 s)", 3),
    ("delay_late", "d, 1–10 s fit (s)", 3),
    ("frame0_over_law_late", "frame 0 / law (1–10 s)", 3),
    ("cooling_20s_over_1s", "rise 20 s / 1 s", 3),
)


def pvc_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Mean, standard deviation, minimum and maximum of every column over the sequences."""
    out: dict[str, Any] = {"sequences": len(rows)}
    for key, _, _ in _PVC_COLS:
        vals = np.array([float(r[key]) for r in rows if r.get(key) is not None], dtype=float)
        if vals.size:
            out[key] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if vals.size > 1 else 0.0,
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
    return out


def pvc_table(rows: Sequence[dict[str, Any]]) -> str:
    headers = ["sequence", "holes in window", *(h for _, h, _ in _PVC_COLS)]
    body = [
        [r["sequence"], r["defects_in_window"], *(_fmt(r.get(k), dg) for k, _, dg in _PVC_COLS)]
        for r in rows
    ]
    s = pvc_summary(rows)
    if len(rows) > 1:
        body.append(
            [
                f"mean ± std ({len(rows)})",
                "",
                *(
                    f"{_fmt(s[k]['mean'], dg)} ± {_fmt(s[k]['std'], 2)}" if k in s else "—"
                    for k, _, dg in _PVC_COLS
                ),
            ]
        )
        body.append(
            [
                "median",
                "",
                *(
                    _fmt(np.median([float(r[k]) for r in rows if r.get(k) is not None]), dg)
                    for k, _, dg in _PVC_COLS
                ),
            ]
        )
    return markdown_table(headers, body)


# =============================================================================================
# lotus: the scatter kernel on the unused projections
# =============================================================================================
_SCATTER_BODY = '''
PARAMS = {
    "det_shift_mm": {"init": 0.0, "min": -1.5, "max": 1.5},
    "air_offset": {"init": $offset, "min": -0.2, "max": 0.3},
    "bh": {"init": 0.0, "min": -0.2, "max": 0.2},
    "scatter_frac": {"init": 0.02, "min": 0.0, "max": 0.3},
    "scatter_width_bins": {"init": 8.0, "min": 2.0, "max": 30.0, "log": True},
}
PRIOR = "$prior"
NOISE = "auto"
REPRESENTATION = "neural"


def scatter_blur(img, sigma):
    """Wide Gaussian kernel along the detector (the last axis), edge-replicated."""
    r = 90
    j = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-0.5 * (j / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    padded = torch.nn.functional.pad(img[:, None, :], (r, r), mode="replicate")
    return torch.nn.functional.conv1d(padded, k)[:, 0, :]


def forward(x, p):
    line = FANBEAM({"mu": x}, det_shift=p["det_shift_mm"])
    primary = torch.exp(-(line + p["bh"] * line**2))  # transmitted fraction, beam hardening
    halo = scatter_blur(primary, p["scatter_width_bins"])  # scattered fraction: a wide kernel
    total = (1.0 - p["scatter_frac"]) * primary + p["scatter_frac"] * halo
    return -torch.log(total) + p["air_offset"]
'''

_SCATTER_DOC = (
    "Reference model with a scatter kernel: the exported projections are -log of the "
    "transmitted fraction plus an air offset, where the fraction is (1 - f) exp(-(L + b L^2)) + "
    "f K * exp(-(L + b L^2)): the primary beam through the line integrals L of the nominal "
    "fan-beam geometry with a fitted detector shift and quadratic beam hardening, and a "
    "scattered part, a wide Gaussian kernel K along the detector (fitted width) holding a "
    "fitted fraction f of the signal; weak TV prior."
)


def lotus_scatter_source(reference: str) -> str:
    """The lotus reference model file with a scatter kernel (:data:`_SCATTER_DOC`): the
    reference's header (imports and projector) and prior, its parameters plus a scatter
    fraction and a kernel width."""
    from .transfer import _node_span, _spans, _top_assign, read_params

    tree = ast.parse(reference)
    node = _top_assign(tree, "PARAMS")
    prior_node = _top_assign(tree, "PRIOR")
    if node is None or prior_node is None:
        raise ValueError("the reference model has no PARAMS / PRIOR")
    _, starts = _spans(reference)
    head = reference.encode("utf-8")[: _node_span(starts, node)[0]].decode("utf-8")
    doc = tree.body[0]
    if isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant):
        a, b = _node_span(starts, doc)
        raw = reference.encode("utf-8")
        head = (raw[:a] + f'"""{_SCATTER_DOC}"""'.encode() + raw[b : len(head.encode())]).decode()
    offset = float(read_params(reference)["air_offset"].get("init", 0.05))
    prior = ast.literal_eval(prior_node.value)
    body = string.Template(_SCATTER_BODY).substitute(offset=repr(offset), prior=prior)
    return head.rstrip("\n") + "\n" + body


def lotus_scatter(
    out: str | Path,
    *,
    task: Any = None,
    seed: int = 0,
    device: str = "auto",
    budget: str | int | None = None,
    timeout: float | None = None,
) -> list[dict[str, Any]]:
    """The reference model with and without a scatter kernel, each fitted on the task's 120
    views (the task's budget) and then predicting the 240 projections of the scan that the
    task never uses (:func:`~.transfer.transfer_test`, ``predict``). ``task``: the lotus task
    with its hidden part, or its directory (default: generated, which builds the lotus
    reference)."""
    from ..task import Task
    from .baselines import FIXED_TIMEOUT, reference_source, run_fixed_model
    from .evaluate import evaluate
    from .tasks import lotus_unused_views, make_task
    from .transfer import transfer_test

    out_p = Path(out)
    if task is None:
        task = make_task("real_lotus_ct", seed=seed)
    elif not isinstance(task, Task):
        task = Task.load(Path(task), hidden=True)
    views = lotus_unused_views()
    ref = reference_source(task)
    rows = []
    for label, slug, src in (
        ("reference", "reference", ref),
        ("reference + scatter kernel", "reference_scatter", lotus_scatter_source(ref)),
    ):
        d = out_p / "lotus_scatter" / slug
        packet = run_fixed_model(
            task,
            src,
            d,
            budget,
            seed,
            model_id=slug,
            device=device,
            timeout=FIXED_TIMEOUT if timeout is None else float(timeout),
        )
        res = evaluate(task, d / "experiment", source=src, rounds_detail=False)
        tr = transfer_test(
            "real_lotus_ct",
            src,
            packet.params,
            d / "transfer",
            "predict",
            field=packet.recon,
            task=task,
            recording=views,
            seed=seed,
            device=device,
        )
        rows.append(
            {
                "model": label,
                "ok": bool(res.get("ok")) and bool(tr.get("ok")),
                "error": res.get("error") or tr.get("error"),
                "chi_fit": res.get("chi_fit"),
                "predictive_chi": res.get("predictive_chi"),
                "transfer_chi": tr.get("transfer_chi"),
                "transfer_chi_batches": tr.get("transfer_chi_batches"),
                "psnr": res.get("psnr"),
                "ssim": res.get("ssim"),
                "params": res.get("params"),
                "seconds": (packet.run.seconds if packet.run else None),
            }
        )
    return rows


def lotus_table(rows: Sequence[dict[str, Any]]) -> str:
    headers = [
        "model",
        "χ_fit",
        "predictive χ (20 held-out views)",
        "transfer χ (240 unused views)",
        "χ at +1° / +2°",
        "PSNR (dB)",
        "SSIM",
        "fitted",
    ]
    body = []
    for r in rows:
        b = r.get("transfer_chi_batches") or []
        p = r.get("params") or {}
        fitted = ", ".join(f"{k} {_fmt(v, 3)}" for k, v in p.items())
        body.append(
            [
                r["model"] + ("" if r.get("ok") else f" (failed: {r.get('error')})"),
                _fmt(r.get("chi_fit"), 4),
                _fmt(r.get("predictive_chi"), 4),
                _fmt(r.get("transfer_chi"), 4),
                " / ".join(_fmt(v, 4) for v in b) or "—",
                _fmt(r.get("psnr"), 4),
                _fmt(r.get("ssim"), 3),
                fitted or "—",
            ]
        )
    return markdown_table(headers, body)


# =============================================================================================
# command line
# =============================================================================================
FACTS = ("walnut", "pvc", "lotus")


def facts_markdown(data: dict[str, Any]) -> str:
    """The markdown of the checks in ``data`` (the content of ``facts.json``)."""
    md = ["# Instrument facts, checked on the recordings", ""]
    if data.get("walnut_open_beam"):
        md += [
            "## Walnut scanner: open-beam level per projection",
            "",
            "Mean of the outer 56 detector pixels at both ends of every projection (air). Noise: "
            "robust σ of the change between consecutive projections over √2; a step is a change "
            f"beyond {STEP_SIGMA:g} robust σ.",
            "",
            walnut_table(data["walnut_open_beam"]),
            "",
        ]
    if data.get("pvc_first_frame"):
        md += [
            "## PVC-Infrared: the first frames after the flash",
            "",
            "Sound plate of the task's window (pixels more than 8 camera pixels from a dataset "
            "defect), rise above the pre-flash level; frame 0 is the first camera frame after "
            "the flash, frame 1 the next (0.1 s later). The semi-infinite law A (t + d)^-1/2 is "
            "fitted over 0.1–1 s and over 1–10 s (t from frame 0) and extrapolated to frame 0.",
            "",
            pvc_table(data["pvc_first_frame"]),
            "",
        ]
    if data.get("lotus_scatter"):
        md += [
            "## Lotus scanner: a scatter kernel on the unused projections",
            "",
            "Both models fitted on the task's 120 views (the task's budget); `transfer χ` is "
            "the RMS of (data − prediction) / σ over the 240 projections of the scan the task "
            "never uses (σ of the task).",
            "",
            lotus_table(data["lotus_scatter"]),
            "",
        ]
    return "\n".join(md)


def run_facts(
    out: str | Path,
    *,
    skip: Sequence[str] = (),
    device: str = "auto",
    budget: str | int | None = None,
    seed: int = 0,
    lotus_task: str | Path | None = None,
) -> str:
    """Run the checks on the recordings under ``$NEFI_DATA`` and write ``OUT/facts.json`` (the
    checks of earlier calls are kept) and ``OUT/facts.md``; returns the markdown.
    ``lotus_task``: a directory of the lotus task with its hidden part (saves rebuilding the
    lotus reference)."""
    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {}
    if (out_p / "facts.json").is_file():
        try:
            data = json.loads((out_p / "facts.json").read_text())
        except (OSError, ValueError):
            data = {}
    if "walnut" not in skip:
        data["walnut_open_beam"] = walnut_open_beam()
    if "pvc" not in skip:
        rows = pvc_first_frame()
        data["pvc_first_frame"] = rows
        data["pvc_summary"] = pvc_summary(rows)
    if "lotus" not in skip:
        data["lotus_scatter"] = lotus_scatter(
            out_p, task=lotus_task, seed=seed, device=device, budget=budget
        )
    text = facts_markdown(data)
    (out_p / "facts.md").write_text(text)
    (out_p / "facts.json").write_text(json.dumps(data, indent=1, default=str))
    return text


def main(argv: list[str] | None = None) -> int:
    """``python -m nefi.scientist.bench.facts --out DIR [--skip walnut,pvc,lotus]``."""
    ap = argparse.ArgumentParser(prog="python -m nefi.scientist.bench.facts")
    ap.add_argument("--out", required=True, help="output directory (facts.md, facts.json)")
    ap.add_argument(
        "--skip", default="", help="comma-separated checks to skip: " + ", ".join(FACTS)
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--budget", default=None, help="replaces the lotus task budget (tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lotus-task", default=None, help="lotus task directory (hidden files)")
    a = ap.parse_args(argv)
    budget = int(a.budget) if a.budget and str(a.budget).isdigit() else a.budget
    skip = [s.strip() for s in a.skip.split(",") if s.strip()]
    text = run_facts(
        a.out, skip=skip, device=a.device, budget=budget, seed=a.seed, lotus_task=a.lotus_task
    )
    print(text)
    return 0


__all__ = [
    "drift_facts",
    "facts_markdown",
    "lotus_scatter",
    "lotus_scatter_source",
    "open_beam_levels",
    "pvc_first_frame",
    "pvc_sequences",
    "pvc_summary",
    "run_facts",
    "semi_infinite_fit",
    "walnut_open_beam",
]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
