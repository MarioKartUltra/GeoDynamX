# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Microstructure and bounds analyzer and the Null model field stage on a label field."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("numba")

from dynamix.core import npoint  # noqa: E402
from dynamix.core.frames import LocalFrame  # noqa: E402
from dynamix.core.rasterfield import RasterField  # noqa: E402
from dynamix.devices.microstructure import Microstructure  # noqa: E402
from dynamix.devices.null_model import NullModel  # noqa: E402


def field_of(values):
    ny, nx = values.shape
    return RasterField(name="f", values=values, frame=LocalFrame(units="px"), x_axis=np.arange(float(nx)),
                       y_axis=np.arange(float(ny)))


def defaults(device, **over):
    return {**{p.name: p.default for p in device.params}, **over}


@pytest.fixture(scope="module")
def labels():
    return npoint.boolean_model((192, 192), 8, np.log(2.0) / (np.pi * 64), seed=1)


def test_microstructure_reports_nested_bounds_and_the_solved_value_between_them(labels):
    dev = Microstructure()
    res = dev.compute(field_of(labels), defaults(dev, solve=True, r_max=48))
    b = res["bounds"]
    assert b["wiener"][0] < b["hashin_shtrikman"][0] < b["four_point"][0] < b["four_point"][1] < b["hashin_shtrikman"][1]
    assert b["four_point"][0] < res["solved"]["isotropic"] < b["four_point"][1]
    assert res["phi"] == pytest.approx(float(np.mean(labels == 1))) and 0 < res["zeta2"] < 1
    assert res["small_lag"]["exponent"] == pytest.approx(1.0, abs=0.15)
    assert res["clusters"][8]["clusters"] <= res["clusters"][4]["clusters"]
    assert res["L"][0] == pytest.approx(res["phi"]) and res["r"].size == res["L"].size
    text = dev.reading(res, {})
    assert "four-point" in text and "solved" in text and "clusters (8-rule)" in text
    names = [c.name for c in dev.curves(res, None, {})]
    assert "coarseness C(L)" in names and "lineal path L(z)" in names and len(names) == 6


def test_microstructure_keeps_to_the_aperiodic_statistics_on_a_masked_field(labels):
    dev = Microstructure()
    holed = labels.copy()
    holed[:20, :30] = np.nan
    res = dev.compute(field_of(holed), defaults(dev, solve=True, r_max=48))
    assert "coarseness" not in res and "zeta2" not in res and "solved" not in res
    assert set(res["bounds"]) == {"wiener", "hashin_shtrikman"} and res["warnings"]
    assert "Hashin–Shtrikman" in dev.reading(res, {})


def test_microstructure_refuses_a_continuous_field():
    dev = Microstructure()
    with pytest.raises(ValueError, match="binarize first"):
        dev.compute(field_of(np.random.default_rng(0).standard_normal((32, 32))), defaults(dev))


@pytest.mark.parametrize("method", ["anneal_s2", "anneal_s2_lineal", "gaussian_cut"])
def test_null_model_keeps_the_fraction_and_the_two_point_function(labels, method):
    dev = NullModel()
    out = dev.compute(field_of(labels), defaults(dev, method=method, r_max=16, sweeps=20.0))
    stamp = out.provenance["null_model"]
    assert out.values.shape == labels.shape and set(np.unique(out.values)) == {0.0, 1.0}
    assert out.values.mean() == pytest.approx(stamp["phi"], abs=1e-3)
    assert stamp["s2_miss"] < {"gaussian_cut": 0.06, "anneal_s2_lineal": 0.02, "anneal_s2": 0.01}[method]
    assert not np.array_equal(out.values, labels) and "S₂ within" in dev.reading(out, {})


def test_null_model_randomizes_the_phases_of_a_continuous_field_and_refuses_holes():
    dev = NullModel()
    f = np.random.default_rng(0).standard_normal((48, 48)).cumsum(1)
    out = dev.compute(field_of(f), defaults(dev, method="phase_randomized"))
    assert np.abs(np.fft.rfft2(out.values)) == pytest.approx(np.abs(np.fft.rfft2(f)), rel=1e-6, abs=1e-6)
    assert dev.inactive_params({"method": "phase_randomized"}) == {"phase", "r_max", "sweeps"}
    f[3, 3] = np.nan
    with pytest.raises(ValueError, match="invalid pixels"):
        dev.compute(field_of(f), defaults(dev, method="phase_randomized"))
