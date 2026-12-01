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


def test_the_provenance_record_names_the_lag_microstructure_used(labels, clean_registry, tmp_path):
    """The knob asks 128 px; a 64-px field holds the lag to 32, and the record's method report says
    so beside the knob."""
    from tests.test_binarize import _method_reports

    params = defaults(Microstructure())
    res, (report,) = _method_reports([("microstructure", params)], field_of(labels[:64, :64]), tmp_path)
    assert params["r_max"] == 128 and res["r_max"] == 32 and report == {"r_max": 32}


@pytest.mark.parametrize("method", ["anneal_s2", "gaussian_cut", "phase_randomized"])
def test_the_provenance_record_names_what_the_null_model_kept_and_reached(labels, clean_registry, tmp_path,
                                                                         method):
    """The stamp's numbers the knobs do not hold: φ, the lag held inside both grids, the annealing's
    energy and acceptance or the level cut's clipped share, the miss on S₂, the realization's size
    and, under a send, the size of the field the statistics were read from."""
    from tests.test_binarize import _method_reports

    dev = NullModel()
    host = field_of(np.random.default_rng(3).standard_normal((48, 64)))
    sends = sent(labels if method != "phase_randomized" else host.values, f"rec-{method}")
    params = defaults(dev, method=method, r_max=48, sweeps=5.0, _sends=sends)
    out, (report,) = _method_reports([("null_model", params)], host, tmp_path)
    stamp = out.provenance["null_model"]
    reached = {"anneal_s2": ("energy", "acceptance"), "gaussian_cut": ("clipped",), "phase_randomized": ()}[method]
    kept = {} if method == "phase_randomized" else {"phi": stamp["phi"], "r_max": 23, "s2_miss": stamp["s2_miss"]}
    assert stamp.get("r_max", 23) == 23                           # half the host's 48 px, less one
    assert report == {**kept, **{k: stamp[k] for k in reached}, "shape": [48, 64],
                      "target": {"shape": list(stamp["target"]["shape"])}}
    assert stamp["target"]["shape"] == ([192, 192] if method != "phase_randomized" else [48, 64])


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


def sent(values, stamp, label="A (layer)", step=1.0):
    """A layer send of ``values``: its plane filed under ``stamp``, as the shell files what a layer shows."""
    import json

    from dynamix.core.bus import register_plane

    ny, nx = values.shape
    register_plane(stamp, RasterField(name="a", values=values, frame=LocalFrame(units="px"),
                                      x_axis=step * np.arange(float(nx)), y_axis=step * np.arange(float(ny))))
    return json.dumps([{"layer": 7, "stamp": stamp, "label": label}])


@pytest.mark.parametrize("method", ["anneal_s2", "anneal_s2_lineal", "gaussian_cut"])
def test_null_model_reads_its_statistics_from_a_send_and_builds_on_the_host(labels, method):
    from dynamix.core import reconstruction as rc

    dev = NullModel()
    host = field_of(np.random.default_rng(3).standard_normal((96, 128)))        # any field: it only fixes the grid
    params = defaults(dev, method=method, r_max=16, sweeps=20.0, _sends=sent(labels, f"t-{method}"))
    out = dev.compute(host, params)
    stamp = out.provenance["null_model"]
    assert out.values.shape == (96, 128) and set(np.unique(out.values)) == {0.0, 1.0}
    phi = float(np.mean(labels == 1))
    assert stamp["phi"] == pytest.approx(phi) and out.values.mean() == pytest.approx(phi, abs=1e-3)
    assert stamp["target"] == {"label": "A (layer)", "shape": [192, 192],
                               "send": {"layer": 7, "stamp": f"t-{method}", "label": "A (layer)"}}
    got, want = rc.directional_s2(out.values == 1, 16), rc.directional_s2(labels == 1, 16)       # held against the SENT field's
    assert stamp["s2_miss"] == pytest.approx(max(np.abs(got[k] - 0.5 * (want["x"] + want["y"])).max() for k in "xy"))
    assert stamp["s2_miss"] < {"gaussian_cut": 0.08, "anneal_s2_lineal": 0.03, "anneal_s2": 0.02}[method]
    assert "statistics of A (layer) (192 × 192 px)" in dev.reading(out, params)
    np.testing.assert_array_equal(dev.compute(host, params).values, out.values)
    other = dev.compute(host, {**params, "_sends": sent(labels, f"u-{method}", label="B (layer)")})
    assert other.name != out.name                                   # the name follows the send, as a bus's does


def test_null_model_without_a_send_is_what_it_was(labels):
    import hashlib
    import json

    dev = NullModel()
    own = {"method": "anneal_s2", "phase": 1, "r_max": 16, "sweeps": 20.0, "seed": 0}
    out = dev.compute(field_of(labels), dict(own))                  # a recipe saved before the tool read sends
    same = dev.compute(field_of(labels), {**own, "_sends": "[]"})
    tag = hashlib.sha1(json.dumps(own, sort_keys=True, default=str).encode()).hexdigest()[:8]
    assert out.name == same.name == f"f+null{tag}" and "target" not in out.provenance["null_model"]
    np.testing.assert_array_equal(out.values, same.values)
    assert dev.cache_key("src", {**own, "_sends": "[]"}) == dev.cache_key("src", own)
    assert dev.declares_sends and "statistics of" not in dev.reading(out, own)


def test_null_model_refuses_a_send_it_cannot_read_statistics_from(labels):
    import json

    dev = NullModel()
    host = field_of(np.zeros((64, 64)))
    two = json.dumps(json.loads(sent(labels, "r1")) + json.loads(sent(labels, "r2")))
    with pytest.raises(ValueError, match="one send"):
        dev.compute(host, defaults(dev, _sends=two))
    with pytest.raises(ValueError, match="pixel step"):
        dev.compute(host, defaults(dev, _sends=sent(labels, "r3", step=2.0)))
    with pytest.raises(ValueError, match="binarize first"):
        dev.compute(host, defaults(dev, _sends=sent(np.random.default_rng(0).standard_normal((64, 64)), "r4")))
    holed = labels.copy()
    holed[0, 0] = np.nan
    with pytest.raises(ValueError, match="A \\(layer\\) holds invalid pixels"):
        dev.compute(host, defaults(dev, _sends=sent(holed, "r5")))
    with pytest.raises(ValueError, match="not computed yet"):
        dev.compute(host, defaults(dev, _sends=json.dumps([{"layer": 9, "stamp": "never filed", "label": "B (layer)"}])))
    f = np.random.default_rng(1).standard_normal((64, 64)).cumsum(1)
    out = dev.compute(host, defaults(dev, method="phase_randomized", _sends=sent(f, "r6")))
    assert np.abs(np.fft.rfft2(out.values)) == pytest.approx(np.abs(np.fft.rfft2(f)), rel=1e-6, abs=1e-6)
    with pytest.raises(ValueError, match="the size of this field"):
        dev.compute(field_of(np.zeros((32, 64))), defaults(dev, method="phase_randomized", _sends=sent(f, "r7")))
