# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Binarize: a label field of two or more phases from any field, the divide seeded by the
histogram's valley or slid by hand, the phases by quantiles or edges; the stamp on the field."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from dynamix.core import phases
from dynamix.core.rasterfield import RasterField
from dynamix.devices.binarize import Binarize
from dynamix.model.device import defaults_for, is_transform


def _field(vals, name="f.npy"):
    return RasterField._from_bare_array(np.asarray(vals, dtype=np.float64), Path(name))


def _params(**over):
    d = defaults_for(Binarize())
    d.update(over)
    return d


def _bimodal(n=200, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(-1.0, 0.25, (n, n // 2))
    b = rng.normal(1.0, 0.25, (n, n - n // 2))
    return np.concatenate([a, b], axis=1)


def _method_reports(steps, field, tmp_path) -> tuple:
    """``(result, reports)``: the chain ``steps`` (device name, params) run on ``field`` and the
    record of its export written, checked by the gprv library and read as strict JSON; ``reports``
    holds each step's method report, None where a step has none. Needs ``clean_registry``."""
    gprv = pytest.importorskip("gprv")
    from dynamix.devices import register_builtin_devices
    from dynamix.engine.cache import Cache
    from dynamix.engine.gprv_export import write_record
    from dynamix.engine.resolve import resolve
    from dynamix.model.chain import Chain, DeviceRef
    from dynamix.model.project import Project

    register_builtin_devices()
    project = Project()
    source = project.add_source("input.npz", sha256="a" * 64)
    layer = project.add_layer("test", source.source_id, Chain(tuple(DeviceRef(n, dict(p)) for n, p in steps)))
    result = resolve(layer, field, Cache()).result
    out = tmp_path / "export.npz"
    out.write_bytes(b"exported bytes")
    data = write_record(project, layer, out, export="derived_npz", result=result).read_bytes()
    assert gprv.check(data) == []

    def refuse(name):
        raise ValueError(f"{name} is not JSON")

    record = json.loads(data, parse_constant=refuse)
    return result, [next((r["description"] for r in st.get("report", []) if r["name"] == "method"), None)
                    for st in record["processStep"][:-1]]


def test_the_record_names_the_divides_the_labels_were_cut_at_and_how_they_were_found(clean_registry, tmp_path):
    out, (report,) = _method_reports([("binarize", _params())], _field(_bimodal() + 0.4), tmp_path)
    stamp = out.provenance["binarize"]
    assert stamp["how"] == "valley" and abs(stamp["divides"][0] - 0.4) < 0.3    # the knob's divide stays 0
    assert report == {"divides": stamp["divides"], "how": "valley"}
    _slid, (report,) = _method_reports([("binarize", _params(divide_from="slider", divide=0.25))],
                                       _field(_bimodal()), tmp_path)
    assert report == {"divides": [0.25], "how": "slider"}


def test_the_valley_sits_between_two_modes_and_the_median_stands_in_for_one():
    d, how = phases.valley(_bimodal())
    assert how == "valley" and abs(d) < 0.3                                  # the floor between −1 and +1
    one = np.random.default_rng(1).normal(0.4, 0.2, (100, 100))
    d, how = phases.valley(one)
    assert how == "median" and abs(d - np.median(one)) < 1e-12
    assert phases.valley(np.full((3, 3), np.nan))[1] == "median"             # nothing finite: no crash


@pytest.mark.parametrize("weights, between", [((3, 5, 1), (0.0, 5.0)), ((1, 5, 3), (5.0, 10.0))])
def test_the_valley_lies_between_the_two_highest_of_three_modes(weights, between):
    """The second mode may stand on either side of the highest; a smaller third mode beyond the
    highest takes no part."""
    rng = np.random.default_rng(0)
    sample = np.concatenate([rng.normal(m, 0.6, 4000 * w) for m, w in zip((0.0, 5.0, 10.0), weights)])
    d, how = phases.valley(sample)
    assert how == "valley" and between[0] + 1.5 < d < between[1] - 1.5


def test_binarize_labels_keep_nan_and_follow_the_divides_and_the_side():
    v = np.array([[0.0, 1.0, 2.0], [np.nan, 1.5, 0.5]])
    out = phases.binarize(v, [1.0])
    assert out.dtype == np.float32
    assert np.array_equal(np.isnan(out), np.isnan(v))
    assert out[0].tolist() == [0.0, 1.0, 1.0] and out[1, 1:].tolist() == [1.0, 0.0]
    flipped = phases.binarize(v, [1.0], high_is_one=False)
    assert flipped[0].tolist() == [1.0, 0.0, 0.0]
    three = phases.binarize(v, [0.75, 1.25])
    assert three[0].tolist() == [0.0, 1.0, 2.0] and three[1, 1:].tolist() == [2.0, 0.0]
    q = phases.quantile_divides(np.arange(100.0), 4)
    np.testing.assert_allclose(q, [24.75, 49.5, 74.25])


def test_the_device_is_a_field_stage_whose_output_carries_the_stamp_and_moves_the_source():
    dev = Binarize()
    assert is_transform(dev) and dev.field_stage and dev.roi_margin(_params()) == 0
    field = _field(_bimodal())
    field.provenance["source"] = "/data/raw.tif"
    out = dev.compute(field, _params())
    assert isinstance(out, RasterField)
    finite = np.isfinite(out.values)
    assert set(np.unique(out.values[finite])) == {0.0, 1.0}                 # labels, whatever the field's dtype
    stamp = out.provenance["binarize"]
    assert stamp["how"] == "valley" and abs(stamp["divides"][0]) < 0.3 and stamp["phases"] == 2
    assert abs(sum(stamp["fractions"]) - 1.0) < 1e-9 and abs(stamp["fractions"][1] - 0.5) < 0.02
    assert "source" not in out.provenance and out.provenance["binarize_source"] == "/data/raw.tif"
    assert out.name.startswith(field.name + "+binarize")
    assert dev.reading(out, _params()).startswith("divide ")
    lo, hi, snap = dev.data_hints(out, _params())["divide"]
    assert lo < snap < hi and abs(snap - stamp["divides"][0]) < 1e-12
    with pytest.raises(ValueError, match="FIELD"):
        dev.compute({"h_map": np.zeros((4, 4))}, _params())


def test_the_slider_the_quantiles_and_the_edges_rule_when_asked():
    dev = Binarize()
    field = _field(np.arange(100.0).reshape(10, 10))
    slid = dev.compute(field, _params(divide_from="slider", divide=30.0))
    assert slid.provenance["binarize"]["how"] == "slider"
    assert np.isclose(np.nanmean(slid.values), 0.7)                          # 70 of 100 values at or above 30
    quart = dev.compute(field, _params(phases=4))
    assert quart.provenance["binarize"]["how"] == "quantiles" and set(np.unique(quart.values)) == {0.0, 1.0, 2.0, 3.0}
    edged = dev.compute(field, _params(phases=3, edges="10, 90"))
    assert edged.provenance["binarize"]["how"] == "edges"
    assert np.isclose(np.mean(edged.values == 1.0), 0.8)
    with pytest.raises(ValueError, match="need 2 edges"):
        dev.compute(field, _params(phases=3, edges="10"))
    assert dev.inactive_params(_params()) == {"edges", "divide"}
    assert dev.inactive_params(_params(divide_from="slider")) == {"edges"}
    assert dev.inactive_params(_params(phases=3)) == set()


def test_a_stack_is_binarized_on_its_chosen_band():
    dev = Binarize()
    stack = np.stack([_bimodal(seed=1), np.zeros((200, 200))], axis=-1)
    field = RasterField._from_bare_array(stack, Path("s.npy"))
    with pytest.raises(ValueError, match="target_band"):
        dev.compute(field, _params())
    out = dev.compute(field, _params(target_band="1"))
    assert out.values.shape == (200, 200) and out.provenance["binarize"]["band"] == 0
