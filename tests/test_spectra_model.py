# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The spectrum pipeline's objects (``dynamix.model.spectra``, spec 48 §3.1): the two records
validate, serialise and compare the way the registry and the records need."""
from __future__ import annotations

import json

import numpy as np
import pytest

from dynamix.model.spectra import (
    CURVES,
    KINDS,
    PartitionFunctions,
    Spectrum,
    Symbology,
    renyi_dq,
    tangent_at,
)


def _binomial_curves(p=0.3, n=41):
    """The exact binomial measure's curves on a q grid that holds q = 1: τ(q) = −log2(p^q + (1−p)^q),
    the direct α(q) and f(q) from the tilted weights."""
    q = np.linspace(-3.0, 5.0, n)
    pq, rq = p ** q, (1 - p) ** q
    tau = -np.log2(pq + rq)
    w = pq / (pq + rq)
    alpha = -(w * np.log2(p) + (1 - w) * np.log2(1 - p))
    f = -(w * np.log2(w) + (1 - w) * np.log2(1 - w))
    return q, tau, alpha, f


def _identity(window=(1.0, 5.0), **settings):
    return {"tool": {"recipe": "k1", "layer_id": "L1", "layer": "A"}, "scale_window": window,
            "fit_mode": "naive", "table": "std", "settings": {"eta": 0.0, **settings}}


def _spectrum(kind="canonical", with_curves=True, **kw):
    q, tau, alpha, f = _binomial_curves()
    curves = {"tau": (q, tau), "h": (q, alpha), "D": (q, f)} if with_curves else {}
    return Spectrum(name=kw.pop("name", "binomial"), full_name="binomial · A", kind=kind, h=alpha, D=f,
                    identity=_identity(), curves=curves, **kw)


def test_spectrum_validates_lengths_classes_and_bars():
    s = _spectrum()
    assert set(s.curves) == {"tau", "h", "D"} and s.q is not None and s.tau is not None
    assert s.point_class.tolist() == ["estimate"] * s.h.size and not s.has_bounds
    with pytest.raises(ValueError):
        Spectrum(name="x", full_name="x", kind="canonical", h=[0.1, 0.2], D=[1.0])
    with pytest.raises(ValueError):
        Spectrum(name="x", full_name="x", kind="canonical", h=[0.1, 0.2], D=[1.0, 1.0], point_class=["estimate"])
    with pytest.raises(ValueError):
        Spectrum(name="x", full_name="x", kind="canonical", h=[0.1, 0.2], D=[1.0, 1.0], point_class=["a", "b"])
    unnamed = Spectrum(name="x", full_name="x", kind="canonical", h=[0.1, 0.2], D=[1.0, 1.0], dD=[0.1, 0.1])
    assert unnamed.has_errors and not unnamed.bars_named
    ok = Spectrum(name="x", full_name="x", kind="canonical", h=[0.1, 0.2], D=[1.0, 1.0], dD=[0.1, 0.1],
                  err_kind="se_fit")
    assert ok.has_errors and ok.bars_named
    with pytest.raises(ValueError):
        Spectrum(name="x", full_name="x", kind="nope", h=[0.1], D=[1.0])
    with pytest.raises(ValueError):
        Spectrum(name="x", full_name="x", kind="canonical", h=[0.1], D=[1.0], type="density")
    with pytest.raises(ValueError):
        Spectrum(name="x", full_name="x", kind="canonical", h=[0.1], D=[1.0], curves={"z": ([1.0], [1.0])})
    assert KINDS[0] == "canonical" and CURVES == ("tau", "h", "D", "c")


def test_point_classes_travel_and_bounds_are_seen():
    classes = ["estimate"] * 39 + ["upper_bound", "unconverged"]
    s = _spectrum(kind="generalized", point_class=classes)
    assert s.has_bounds and s.record()["point_class"][-2:] == ["upper_bound", "unconverged"]


def test_record_and_saved_round_trip_through_json():
    s = _spectrum(dD=np.full(41, 0.05), err_kind="se_fit", err_method="propagated", colour="#aabbcc",
                  symbology={"marker": "s", "marker_size": 6.0, "line": "dashed", "line_width": 2.0})
    s.tangent = tangent_at(s, 1.0)
    s.__post_init__()
    rec = json.loads(json.dumps(s.record()))
    assert rec["kind"] == "canonical" and rec["type"] == "function" and rec["state"] == "live"
    assert rec["symbology"] == {"colour": "#aabbcc", "marker": "s", "marker_size": 6.0, "line": "dashed",
                                "line_width": 2.0, "tangent_line": "dashed", "tangent_width": 1.2,
                                "tangent_label": "value", "tangent_label_pos": None, "bars": True, "tangent": True}
    assert rec["tangent_origin"] == "chosen" and "origin" not in rec["tangent"] and rec["scale_window"] == [1.0, 5.0]
    back = Spectrum.from_saved(json.loads(json.dumps(s.saved())))
    assert back.state == "pinned" and back.key == s.key and back.same_fit_as(s)
    assert np.allclose(back.h, s.h) and np.allclose(back.dD, s.dD) and back.err_kind == "se_fit"
    assert set(back.curves) == set(s.curves) and np.allclose(back.curves["tau"]["values"], s.curves["tau"]["values"])
    assert back.symbology.marker == "s" and back.colour == "#aabbcc" and back.tangent["q_c"] == 1.0
    assert back.tangent_origin == "chosen"


def test_same_fit_ignores_name_state_and_symbology_and_sees_a_changed_window():
    a, b = _spectrum(), _spectrum(name="renamed", colour="#ff0000", state="pinned",
                                  symbology={"marker": "t"})
    assert a.same_fit_as(b) and a.same_as(b)
    c = _spectrum()
    c.identity = _identity(window=(2.0, 6.0))
    assert not a.same_fit_as(c)
    d = _spectrum()
    d.identity = _identity(eta=0.5)
    assert not a.same_fit_as(d)


def test_tangent_at_q_is_exact_on_curves_and_supporting_on_points():
    s = _spectrum()
    t = tangent_at(s, 1.0)
    q, tau, alpha, f = _binomial_curves()
    i = int(np.argmin(np.abs(q - 1.0)))
    assert t["slope"] == 1.0 and abs(t["intercept"]) < 1e-12          # τ(1) = 0: through the origin
    assert abs(t["h_c"] - alpha[i]) < 1e-12 and abs(t["D_c"] - f[i]) < 1e-12
    assert abs(t["h_c"] - t["D_c"]) < 1e-12                           # D₁ = h(1) = D(1)
    t2 = tangent_at(s, 2.0)
    assert abs(t2["intercept"] + tau[int(np.argmin(np.abs(q - 2.0)))]) < 1e-12
    with pytest.raises(ValueError):
        tangent_at(s, 9.0)
    pts = _spectrum(kind="histogram", with_curves=False)
    sup = tangent_at(pts, 1.0)
    assert sup["origin"] == "supporting"
    gap = pts.D - 1.0 * pts.h
    assert sup["intercept"] == pytest.approx(gap.max()) and sup["h_c"] == pts.h[int(np.argmax(gap))]
    assert np.all(pts.D <= sup["slope"] * pts.h + sup["intercept"] + 1e-12)


def test_renyi_dq_reads_d1_directly_and_interpolates_only_without_tables():
    s = _spectrum(type="measure")
    r = renyi_dq(s)
    q, tau, alpha, f = _binomial_curves()
    one = np.isclose(r["q"], 1.0)
    assert one.sum() == 1 and not r["interpolated"]
    assert r["D_q"][one][0] == pytest.approx(f[np.isclose(q, 1.0)][0])        # D₁ = D(1), read, not a limit
    off = ~one
    assert np.allclose(r["D_q"][off], tau[off] / (q[off] - 1.0), atol=1e-10)  # the same Legendre pair
    only_tau = Spectrum(name="t", full_name="t", kind="canonical", h=alpha, D=f, identity=_identity(),
                        curves={"tau": (q, tau)})
    r2 = renyi_dq(only_tau)
    assert r2["interpolated"] and np.isfinite(r2["D_q"][np.isclose(r2["q"], 1.0)]).all()
    assert renyi_dq(_spectrum(with_curves=False)) is None


def test_partition_functions_validate_and_record():
    q, a = np.linspace(-2, 4, 7), np.arange(1.0, 6.0)
    pf = PartitionFunctions(kind="wtmm", q=q, log2_a=a, tables={"Z": np.ones((7, 5)), "h": np.zeros((7, 5))},
                            occupation=np.full(5, 100.0), sample_set={"id": "set1", "table": "cmax"},
                            identity={"layer_id": "L1", "result_key": "r", "recipe_key": "k"}, settings={"eta": 0})
    rec = json.loads(json.dumps(pf.record()))
    assert rec["tables"] == {"Z": [7, 5], "h": [7, 5]} and rec["sample_set"]["table"] == "cmax"
    with pytest.raises(ValueError):
        PartitionFunctions(kind="wtmm", q=q, log2_a=a, tables={"Z": np.ones((5, 7))})
    with pytest.raises(ValueError):
        PartitionFunctions(kind="wtmm", q=q, log2_a=a, occupation=[1.0, 2.0])
    with pytest.raises(ValueError):
        PartitionFunctions(kind="boxes", q=q, log2_a=a)
    free = PartitionFunctions(kind="generalized", q=q, log2_a=a, tables={"tau_g": np.zeros((7, 3, 2))})
    assert free.tables["tau_g"].shape == (7, 3, 2)


def test_symbology_validates():
    assert Symbology().as_dict() == {"marker": "o", "marker_size": 4.0, "line": "solid", "line_width": 1.4,
                                     "tangent_line": "dashed", "tangent_width": 1.2, "tangent_label": "value",
                                     "tangent_label_pos": None}
    moved = Symbology(tangent_label="full", tangent_label_pos=(0.5, 1))
    assert moved.tangent_label_pos == [0.5, 1.0] and moved.tangent_label == "full"
    with pytest.raises(ValueError):
        Symbology(tangent_label="sometimes")
    with pytest.raises(ValueError):
        Symbology(marker="star")
    with pytest.raises(ValueError):
        Symbology(line="wavy")
