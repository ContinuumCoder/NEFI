"""Tests of the differentiable fan-beam projector (``nefi.physics.fanbeam``), tiny CPU grids."""

from __future__ import annotations

import math

import pytest
import torch

import nefi
from nefi.errors import ConfigError, ShapeError
from nefi.physics.fanbeam import FanBeamOperator, disc_projection, fbp
from nefi.registry import get

FOD, FDD = 110.0, 300.0


def _op(n=16, views=12, n_det=24, pixel=0.5, **kw):
    pitch = kw.pop("det_pitch", 1.2 * pixel * FDD / FOD)
    angles = kw.pop("angles_deg", [360.0 * k / views for k in range(views)])
    dom = nefi.Domain.from_spacing((n, n), pixel)
    return FanBeamOperator(
        dom, angles_deg=angles, fod=FOD, fdd=FDD, n_det=n_det, det_pitch=pitch, **kw
    )


def _disc(n, pixel, radius, value=1.0, centre=(0.0, 0.0), ss=8):
    """Area-sampled uniform disc on an ``n x n`` grid centred on the axis (float64)."""
    c = ((torch.arange(n * ss, dtype=torch.float64) + 0.5) / ss - 0.5 * n) * pixel
    r0, r1 = torch.meshgrid(c, c, indexing="ij")
    inside = ((r0 - centre[0]) ** 2 + (r1 - centre[1]) ** 2 <= radius**2).double()
    return value * inside.reshape(n, ss, n, ss).mean((1, 3))


def test_shape_batch_and_registry():
    op = _op()
    x = torch.rand(16, 16)
    y = op({"mu": x})
    assert y.shape == (12, 24) and op.output_shape((8, 8)) == (12, 24)
    xb = torch.stack([x, 2.0 * x, torch.rand(16, 16)])
    yb = op({"mu": xb})
    assert yb.shape == (3, 12, 24)
    assert torch.allclose(yb[0], y, atol=1e-5) and torch.allclose(yb[1], 2.0 * y, atol=1e-5)
    assert get("operator", "fanbeam") is FanBeamOperator
    assert nefi.physics.FanBeamOperator is FanBeamOperator
    with pytest.raises(ShapeError):
        op({"mu": torch.rand(8, 8)})


def test_known_answer_centred_disc():
    """A centred uniform disc: every view sees 2 mu sqrt(R^2 - rho^2) with the ray's distance
    rho = fod |u| / sqrt(fdd^2 + u^2) from the axis."""
    n, pixel, radius, mu = 40, 0.5, 7.0, 0.05
    op = _op(n=n, views=6, n_det=50, pixel=pixel)
    y = op({"mu": _disc(n, pixel, radius, mu)})
    exact = disc_projection(radius, mu, 50, op.det_pitch, FOD, FDD)
    inner = exact > 0.3 * exact.max()
    err = (y - exact).abs()[:, inner].max() / exact.max()
    assert float(err) < 0.02
    spread = (y[:, inner] - y[:1, inner]).abs().max() / exact.max()
    assert float(spread) < 0.01  # every view alike (up to the pixelized edge)
    # sub-rays across each element: a strip integral, close to the central ray for a smooth disc
    strip = _op(n=n, views=6, n_det=50, pixel=pixel, rays_per_bin=3)
    ys = strip({"mu": _disc(n, pixel, radius, mu)})
    assert ys.shape == y.shape and float((ys - y)[:, inner].abs().max()) < 0.02 * float(exact.max())


def test_adjoint_matches_the_explicit_matrix_and_linearity():
    op = _op(n=8, views=5, n_det=10, pixel=1.0, det_shift=0.3, det_tilt=0.02)
    eye = torch.eye(64, dtype=torch.float64).reshape(64, 8, 8)
    mat = op({"mu": eye}).reshape(64, -1).T  # (rays, pixels), columns = unit images
    y = torch.randn(5, 10, dtype=torch.float64)
    assert torch.allclose(op.adjoint(y).reshape(-1), mat.T @ y.reshape(-1), atol=1e-10)
    a, b = torch.rand(8, 8, dtype=torch.float64), torch.rand(8, 8, dtype=torch.float64)
    lhs = op({"mu": 2.0 * a - 0.5 * b})
    assert torch.allclose(lhs, 2.0 * op({"mu": a}) - 0.5 * op({"mu": b}), atol=1e-12)
    assert torch.allclose(lhs.reshape(-1), mat @ (2.0 * a - 0.5 * b).reshape(-1), atol=1e-10)


def test_rotation_and_detector_conventions():
    """theta = 0: source on the row-0 side, element index grows with the column; theta = 90 deg:
    source on the column-0 side, element index grows towards row 0."""
    n, pixel = 32, 0.5
    blob = _disc(n, pixel, 0.8, 1.0, centre=(0.0, 4.0))  # right of the axis (column side)
    op = _op(n=n, views=2, n_det=40, pixel=pixel, angles_deg=[0.0, 90.0])
    y = op({"mu": blob})
    assert int(y[0].argmax()) > 20  # theta = 0: towards high element indices
    below = _disc(n, pixel, 0.8, 1.0, centre=(4.0, 0.0))  # below the axis (higher rows)
    y = op({"mu": below})
    assert int(y[1].argmax()) < 19  # theta = 90: rows grow towards low element indices
    # a positive detector shift moves the trace to lower element indices
    shifted = _op(n=n, views=2, n_det=40, pixel=pixel, angles_deg=[0.0, 90.0], det_shift=2.0)
    assert int(shifted({"mu": blob})[0].argmax()) < int(op({"mu": blob})[0].argmax())


def test_calibration_gradients_match_finite_differences():
    n, pixel = 24, 0.5
    c = (torch.arange(n, dtype=torch.float64) + 0.5 - 0.5 * n) * pixel
    r0, r1 = torch.meshgrid(c, c, indexing="ij")
    x = torch.exp(-((r0 - 1.0) ** 2 + (r1 + 1.5) ** 2) / 6.0)  # smooth, off-centre
    op = _op(n=n, views=4, n_det=30, pixel=pixel, step=0.25)
    target = op({"mu": x}, det_shift=0.4, angle_offset=0.03, det_tilt=0.01).detach()
    for name, value, h in (
        ("det_shift", 0.1, 1e-3),
        ("angle_offset", 0.0, 1e-4),
        ("det_tilt", 0.0, 1e-4),
    ):
        t = torch.tensor(value, dtype=torch.float64, requires_grad=True)

        def loss(v, name=name):
            return ((op({"mu": x}, **{name: v}) - target) ** 2).sum()

        (g,) = torch.autograd.grad(loss(t), t)
        up, down = (torch.tensor(value + s * h, dtype=torch.float64) for s in (1.0, -1.0))
        fd = (loss(up) - loss(down)) / (2 * h)
        assert float(g) == pytest.approx(float(fd), rel=0.05, abs=1e-6), name


def test_trainable_calibration_is_shared_across_resolutions():
    op = _op(n=16, calibrate=("det_shift",), det_shift=0.2)
    assert op.det_shift.requires_grad and not op.angle_offset.requires_grad
    coarse = op.at_resolution((8, 8))
    assert coarse.det_shift is op.det_shift and coarse.output_shape((8, 8)) == (12, 24)
    assert coarse({"mu": torch.rand(8, 8)}).shape == (12, 24)
    assert op.at_resolution((16, 16)) is op
    assert op.calibration()["det_shift"] == pytest.approx(0.2)
    names = [k for k, p in op.named_parameters() if p.requires_grad]
    assert names == ["det_shift"]
    with pytest.raises(ConfigError, match="calibration"):
        _op(calibrate=("magnification",))


def test_filtered_backprojection_recovers_a_disc():
    n, pixel, radius, mu = 32, 0.5, 5.0, 0.04
    op = _op(n=n, views=90, n_det=48, pixel=pixel, det_shift=0.25)
    rec = op.fbp(op({"mu": _disc(n, pixel, radius, mu)}))
    c = (torch.arange(n, dtype=torch.float64) + 0.5 - 0.5 * n) * pixel
    rr = torch.hypot(*torch.meshgrid(c, c, indexing="ij"))
    assert float(rec[rr < 0.6 * radius].mean()) == pytest.approx(mu, rel=0.05)
    assert abs(float(rec[(rr > 1.2 * radius) & (rr < 7.5)].mean())) < 0.05 * mu
    with pytest.raises(ShapeError):
        fbp(torch.rand(4, 48), [0.0, 1.0], op.domain, FOD, FDD, op.det_pitch)


def test_configuration_errors():
    dom = nefi.Domain.from_spacing((8, 8), 1.0)
    with pytest.raises(ConfigError, match="exactly one"):
        FanBeamOperator(dom, fod=FOD, fdd=FDD)
    with pytest.raises(ConfigError, match="exactly one"):
        FanBeamOperator(dom, [0.0], FOD, FDD, angles_deg=[0.0])
    with pytest.raises(ConfigError, match="fod"):
        FanBeamOperator(dom, [0.0], 300.0, 110.0)
    op = FanBeamOperator(dom, angles_deg=[0, 90], fod=FOD, fdd=FDD)
    assert op.n_det == 8 and op.det_pitch == pytest.approx(FDD / FOD)  # pixel-sized elements
    assert math.isclose(op.radius, math.hypot(4.0, 4.0))
