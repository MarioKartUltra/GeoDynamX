# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Finite differences at a lag: the stencils against closed forms, the boundaries against their
numpy constructions, the kernel against its twin, and the device's declarations and stamp."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dynamix.core.finite_difference import difference, difference_numpy, order_of
from dynamix.core.rasterfield import RasterField
from dynamix.devices.finite_difference import FiniteDifference
from dynamix.model.device import defaults_for, is_transform

SCHEMES = ("central", "forward", "backward")
BOUNDARIES = ("aperiodic", "periodic", "reflect")
DIRECTIONS = ("x", "y", "magnitude", "angle", "laplacian")


def _field(vals, name="f.npy"):
    return RasterField._from_bare_array(np.asarray(vals, dtype=np.float64), Path(name))


def _random(ny=37, nx=53, seed=5, nans=0):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((ny, nx))
    for i, j in zip(rng.integers(0, ny, nans), rng.integers(0, nx, nans)):
        v[i, j] = np.nan
    return v


def _interior(out, reach, axis):
    """``out`` without the ``reach`` pixels at both ends of ``axis``."""
    sl = [slice(None), slice(None)]
    sl[axis] = slice(reach, out.shape[axis] - reach)
    return out[tuple(sl)]


# ----------------------------------------------------------------- the stencils, closed forms

@pytest.mark.parametrize("direction", ["x", "y"])
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("lag", [1, 3])
def test_first_differences_of_a_ramp_are_its_slope(direction, scheme, lag):
    """A linear ramp's first difference is its slope at every lag and in every scheme, to the
    rounding of a sum of two products; the aperiodic edges are left out."""
    y, x = np.mgrid[0:24, 0:31]
    slope = 0.37
    ramp = slope * (x if direction == "x" else y) + 2.0
    out = difference(ramp, lag=lag, direction=direction, scheme=scheme, order=1,
                     boundary="aperiodic")
    axis = 1 if direction == "x" else 0
    np.testing.assert_allclose(_interior(out, lag, axis), slope, rtol=1e-12)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("lag", [1, 2])
def test_second_differences_of_a_quadratic_are_its_curvature(scheme, lag):
    """``c x²`` has the second difference ``2c`` in every scheme: the forward and backward
    stencils are the central one shifted by a lag, and a quadratic's second difference does
    not depend on where it is read."""
    y, x = np.mgrid[0:16, 0:40]
    c = 0.21
    out = difference(c * x * x, lag=lag, direction="x", scheme=scheme, order=2,
                     boundary="aperiodic")
    np.testing.assert_allclose(_interior(out, 2 * lag, 1), 2.0 * c, rtol=1e-10)


def test_the_magnitude_of_a_ramp_in_x_is_the_slopes_magnitude():
    y, x = np.mgrid[0:20, 0:20]
    out = difference(-0.5 * x, lag=1, direction="magnitude", scheme="central", order=1,
                     boundary="periodic")
    np.testing.assert_allclose(out[:, 1:-1], 0.5, rtol=1e-12)


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("lag", [1, 2])
def test_the_laplacian_of_a_paraboloid_is_the_sum_of_its_curvatures(scheme, lag):
    """``c x² + d y²`` has the Laplacian ``2c + 2d`` at every lag and in every scheme."""
    y, x = np.mgrid[0:30, 0:40]
    c, d = 0.21, -0.08
    out = difference(c * x * x + d * y * y, lag=lag, direction="laplacian", scheme=scheme,
                     order=2, boundary="aperiodic")
    np.testing.assert_allclose(out[2 * lag:-2 * lag, 2 * lag:-2 * lag], 2.0 * (c + d), rtol=1e-9)


@pytest.mark.parametrize("lag", [1, 3])
def test_the_periodic_central_laplacian_is_the_five_point_stencil(lag):
    v = _random()
    out = difference(v, lag=lag, direction="laplacian", scheme="central", order=2,
                     boundary="periodic")
    want = (np.roll(v, -lag, axis=1) + np.roll(v, lag, axis=1) + np.roll(v, -lag, axis=0)
            + np.roll(v, lag, axis=0) - 4.0 * v) / lag ** 2
    np.testing.assert_allclose(out, want, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("gx, gy", [(2.0, 3.0), (-1.0, 0.5), (0.0, -2.0), (-3.0, 0.0)])
def test_the_angle_of_a_ramp_is_its_gradients_argument(gx, gy):
    """The angle is ``arctan2(dy, dx)`` in radians over the array indices, the pixel frame of a
    WTMM argument: 0 toward increasing column, +π/2 toward increasing row."""
    y, x = np.mgrid[0:20, 0:26]
    out = difference(gx * x + gy * y, lag=2, direction="angle", scheme="central", order=1,
                     boundary="aperiodic")
    np.testing.assert_allclose(out[2:-2, 2:-2], np.arctan2(gy, gx), rtol=1e-12)
    assert np.isnan(out[:2]).all() and np.isnan(out[:, -2:]).all()


def test_the_angle_is_nan_where_the_gradient_vanishes():
    """A flat field has no direction, where ``arctan2(0, 0)`` alone would say 0."""
    out = difference(np.full((12, 15), 3.0), lag=1, direction="angle", scheme="central", order=1,
                     boundary="periodic")
    assert np.isnan(out).all()


@pytest.mark.parametrize("direction, fixed", [("angle", 1), ("laplacian", 2)])
def test_the_angle_and_the_laplacian_fix_their_own_order(direction, fixed):
    """The angle is built from the first differences and the Laplacian from the second,
    whatever ``order`` says; the other directions take it."""
    v = _random()
    kw = dict(lag=2, direction=direction, scheme="forward", boundary="reflect")
    np.testing.assert_array_equal(difference(v, order=1, **kw), difference(v, order=2, **kw))
    assert order_of(direction, 1) == order_of(direction, "2") == fixed
    assert [order_of(d, "2") for d in ("x", "y", "magnitude")] == [2, 2, 2]
    assert order_of("magnitude", 1) == 1


# ---------------------------------------------------------------------------- the boundaries

@pytest.mark.parametrize("lag", [1, 3])
def test_periodic_equals_np_roll(lag):
    """The periodic difference wraps: the central first difference is the rolled field's
    difference over ``2 lag``, to the rounding of one division."""
    v = _random()
    out = difference(v, lag=lag, direction="x", scheme="central", order=1, boundary="periodic")
    want = (np.roll(v, -lag, axis=1) - np.roll(v, lag, axis=1)) / (2 * lag)
    np.testing.assert_allclose(out, want, rtol=1e-12)
    out_y = difference(v, lag=lag, direction="y", scheme="forward", order=1, boundary="periodic")
    np.testing.assert_allclose(out_y, (np.roll(v, -lag, axis=0) - v) / lag, rtol=1e-12)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_aperiodic_leaves_nan_exactly_at_the_stencils_reach(scheme, order):
    """The pixels whose stencil leaves the field are NaN and no other: the central stencil
    reaches ``lag`` both ways, the forward one ``order lag`` ahead, the backward one behind."""
    lag = 2
    v = _random(nans=0)
    for direction, axis in (("x", 1), ("y", 0)):
        out = difference(v, lag=lag, direction=direction, scheme=scheme, order=order,
                         boundary="aperiodic")
        n = v.shape[axis]
        before = lag if scheme == "central" else (order * lag if scheme == "backward" else 0)
        after = lag if scheme == "central" else (order * lag if scheme == "forward" else 0)
        want = np.zeros(n, dtype=bool)
        want[:before] = True
        if after:
            want[n - after:] = True
        got = np.isnan(out).all(axis=1 - axis)
        np.testing.assert_array_equal(got, want)
        assert not np.isnan(out).any(axis=1 - axis)[~want].any()


def test_reflect_mirrors_the_field_without_repeating_its_edge():
    """``reflect`` is ``np.pad(mode="reflect")``: the first pixel's left neighbour is the second
    pixel, so the central first difference of any field is 0 at both edges, and every pixel
    equals the difference read off the padded field."""
    v = _random(seed=9)
    out = difference(v, lag=1, direction="x", scheme="central", order=1, boundary="reflect")
    np.testing.assert_array_equal(out[:, 0], 0.0)
    np.testing.assert_array_equal(out[:, -1], 0.0)
    lag = 3
    p = np.pad(v, ((0, 0), (lag, lag)), mode="reflect")
    want = (p[:, 2 * lag:] - p[:, :-2 * lag]) / (2 * lag)
    out = difference(v, lag=lag, direction="x", scheme="central", order=1, boundary="reflect")
    np.testing.assert_allclose(out, want, rtol=1e-12)
    assert not np.isnan(out).any()


def test_nan_propagates_to_every_pixel_whose_stencil_touches_it():
    """A NaN at ``(i, j)`` makes NaN exactly the pixels whose stencil reads it: the central first
    difference reads ``j ± lag`` and skips ``j`` itself; the second one reads ``j`` as well."""
    v = _random(seed=2)
    i, j, lag = 10, 20, 3
    v[i, j] = np.nan
    first = difference(v, lag=lag, direction="x", scheme="central", order=1, boundary="periodic")
    want = np.zeros(v.shape, dtype=bool)
    want[i, j - lag] = want[i, j + lag] = True
    np.testing.assert_array_equal(np.isnan(first), want)
    second = difference(v, lag=lag, direction="x", scheme="central", order=2, boundary="periodic")
    want[i, j] = True
    np.testing.assert_array_equal(np.isnan(second), want)
    mag = difference(v, lag=lag, direction="magnitude", scheme="central", order=1,
                     boundary="periodic")
    want[:] = False
    want[i, j - lag] = want[i, j + lag] = want[i - lag, j] = want[i + lag, j] = True
    np.testing.assert_array_equal(np.isnan(mag), want)
    kw = dict(lag=lag, scheme="central", order=1, boundary="periodic")
    np.testing.assert_array_equal(np.isnan(difference(v, direction="angle", **kw)), want)
    want[i, j] = True
    np.testing.assert_array_equal(np.isnan(difference(v, direction="laplacian", **kw)), want)


# ------------------------------------------------------------------ the kernel and its twin

@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_kernel_equals_its_numpy_twin(scheme, order, boundary, direction):
    """The kernel sums weighted stencil values pixel by pixel; the twin rolls or pads whole
    arrays and divides at the end: the same operations in a different order, so they agree to
    float32 relative tolerance, NaN for NaN."""
    v = _random(nans=4)
    for lag in (1, 4):
        kw = dict(lag=lag, direction=direction, scheme=scheme, order=order, boundary=boundary)
        out = difference(v, **kw)
        twin = difference_numpy(v, **kw)
        assert out.shape == v.shape and out.dtype == np.float64
        np.testing.assert_array_equal(np.isnan(out), np.isnan(twin))
        np.testing.assert_allclose(out, twin, rtol=1e-6, atol=1e-9, equal_nan=True)


def test_the_core_refuses_what_it_has_no_stencil_for():
    v = _random()
    with pytest.raises(ValueError):
        difference(v, lag=1, direction="x", scheme="central", order=3, boundary="periodic")
    with pytest.raises(ValueError):
        difference(v, lag=1, direction="x", scheme="central", order=1, boundary="mirror")
    with pytest.raises(ValueError):
        difference(v, lag=0, direction="x", scheme="central", order=1, boundary="periodic")
    with pytest.raises(ValueError):
        difference(v[None], lag=1, direction="x", scheme="central", order=1, boundary="periodic")


# -------------------------------------------------------------------------------- the device

def _params(**over):
    d = defaults_for(FiniteDifference())
    d.update(over)
    return d


def test_is_a_field_stage_transform_with_the_declared_defaults():
    dev = FiniteDifference()
    assert is_transform(dev) and dev.field_stage is True
    assert dev.families == ("Data preparation",)
    assert {"FieldStage", "RegionAware"} <= dev.capabilities
    d = defaults_for(dev)
    assert d == {"lag": 1, "direction": "x", "scheme": "central", "order": "1",
                 "boundary": "aperiodic"}


def test_roi_margin_is_the_stencils_reach():
    dev = FiniteDifference()
    assert dev.roi_margin(_params()) == 1
    assert dev.roi_margin(_params(lag=3, order="2")) == 6
    assert dev.roi_margin(_params(lag=5, scheme="forward")) == 5
    assert dev.roi_margin(_params(lag=3, direction="laplacian")) == 6
    assert dev.roi_margin(_params(lag=3, direction="angle", order="2")) == 3


def test_the_angle_and_the_laplacian_are_offered_and_the_order_applies_to_the_rest():
    by_name = {p.name: p for p in FiniteDifference().params}
    assert by_name["direction"].choices == ("x", "y", "magnitude", "angle", "laplacian")
    assert by_name["order"].active_when == ("direction", ("x", "y", "magnitude"))


@pytest.mark.parametrize("direction, used", [("angle", 1), ("laplacian", 2)])
def test_the_stamp_records_the_order_used(direction, used):
    f = _field(_random(seed=3))
    for order in ("1", "2"):
        out = FiniteDifference().compute(f, _params(direction=direction, order=order,
                                                    boundary="periodic"))
        assert out.provenance["finite_difference"]["order"] == used
        want = difference(f.values, lag=1, direction=direction, scheme="central", order=used,
                          boundary="periodic")
        np.testing.assert_array_equal(out.values, want)


def test_the_result_is_the_core_difference_stamped_and_named():
    """The produced field carries the stencil in ``provenance["finite_difference"]`` beside the
    source's own provenance, under a name that keys on the five params."""
    f = _field(_random(seed=1))
    f.provenance["source"] = "f.npy"
    params = _params(lag=2, direction="y", scheme="backward", order="2", boundary="reflect")
    out = FiniteDifference().compute(f, params)
    want = difference(f.values, lag=2, direction="y", scheme="backward", order=2,
                      boundary="reflect")
    np.testing.assert_array_equal(out.values, want)
    assert out.provenance["finite_difference"] == {
        "lag": 2, "direction": "y", "scheme": "backward", "order": 2, "boundary": "reflect"}
    assert out.provenance["source"] == "f.npy"
    assert out.name.startswith("f+diff") and len(out.name) == len("f+diff") + 8
    other = FiniteDifference().compute(f, _params(lag=3))
    assert other.name != out.name and other.name != f.name
    assert FiniteDifference().compute(f, params).name == out.name


def test_a_stack_is_differenced_band_by_band():
    rng = np.random.default_rng(4)
    stack = rng.standard_normal((20, 30, 3))
    f = _field(stack)
    params = _params(direction="magnitude", boundary="periodic")
    out = FiniteDifference().compute(f, params)
    assert out.values.shape == stack.shape
    for k in range(3):
        want = difference(stack[..., k], lag=1, direction="magnitude", scheme="central",
                          order=1, boundary="periodic")
        np.testing.assert_array_equal(out.values[..., k], want)


def test_refuses_to_run_on_a_result():
    with pytest.raises(ValueError):
        FiniteDifference().compute({"extrema": []}, _params())
