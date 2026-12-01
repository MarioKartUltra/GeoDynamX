# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The N-point statistics analyzer on a label field, its window, and the main window's button:
S₂ in both estimators, the chords and the lineal path, the cluster function and S₃, from a
binarized field (spec 52)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from dynamix.core.rasterfield import RasterField
from dynamix.devices.binarize import Binarize
from dynamix.devices.npoint_statistics import NPointStatistics
from dynamix.model.device import defaults_for, is_transform


def _field(vals, name="f.npy"):
    return RasterField._from_bare_array(np.asarray(vals, dtype=np.float64), Path(name))


def _labels(n=192, seed=0):
    """A two-phase field: the Boolean model of the core, as the test oracle makes it."""
    from dynamix.core import npoint

    return npoint.boolean_model((n, n), 8.0, 0.0028, seed)


def _params(**over):
    d = defaults_for(NPointStatistics())
    d.update(over)
    return d


def test_the_analyzer_declares_itself_and_refuses_a_field_that_is_not_labels():
    dev = NPointStatistics()
    assert is_transform(dev) and dev.role == "primary" and dev.roi_margin(_params()) == 0
    with pytest.raises(ValueError, match="binarize first"):
        dev.compute(_field(np.random.default_rng(0).normal(size=(32, 32))), _params(r_max=8))
    with pytest.raises(ValueError, match="label FIELD"):
        dev.compute({"h_map": np.zeros((4, 4))}, _params())
    encore_knobs = {"encore_orders", "encore_points", "encore_randoms", "encore_precision", "encore_rmin"}
    assert dev.inactive_params(_params(clusters=False, three_point="off")) == {"pairs", "seed"} | encore_knobs
    assert dev.inactive_params(_params(chords=False)) == {"quantum"} | encore_knobs


def test_the_result_carries_both_estimators_the_curve_contract_and_a_reading():
    dev = NPointStatistics()
    labels = _labels()
    res = dev.compute(_field(labels), _params(boundary="both", r_max=48, pairs=20_000))
    assert set(res["S2"]) == {"aperiodic", "periodic"}
    for stats in res["S2"].values():
        assert stats["r"][0] == 0 and stats["r"][-1] == 48 and np.isfinite(stats["iso"][:40]).all()
    phi = res["phi"][1] if 1 in res["phi"] else res["phi"]["1"]
    assert abs(res["S2"]["aperiodic"]["iso"][0] - phi) < 1e-9             # S₂(0) is the phase fraction
    assert res["r"].size == res["L"].size == 49 and abs(res["L"][0] - phi) < 1e-9   # the Curve contract: L(0) = φ
    assert np.all(np.diff(res["L"]) <= 1e-12)                                # L never increases
    assert res["C2"]["values"][0] <= res["S2"]["aperiodic"]["iso"][0] + 1e-9 and "clusters" in res["C2"]
    assert "equilateral" in res["S3"] and res["raster_out"].shape == labels.shape
    text = dev.reading(res, _params())
    assert text.startswith("phase 1: φ") and "clusters" in text
    curves = dev.curves(res, None, _params())
    assert {c.name for c in curves[:3]} == {"S₂ aperiodic", "S₂ periodic", "lineal path L(z)"}


def test_binarize_then_npoint_runs_as_a_chain_of_two_devices():
    rng = np.random.default_rng(3)
    field = _field(rng.normal(size=(128, 128)) + np.where(rng.random((128, 128)) < 0.3, 3.0, 0.0))
    labels = Binarize().compute(field, {**defaults_for(Binarize()), "divide_from": "slider", "divide": 1.5})
    res = NPointStatistics().compute(labels, _params(r_max=16, three_point="off", pairs=5_000))
    assert set(res["S2"]) == {"aperiodic"} and not res.get("S3")
    assert 0.2 < res["phi"].get(1, res["phi"].get("1")) < 0.4


def test_the_window_draws_the_panels_and_the_main_window_button_opens_it(qtbot):
    from dynamix.shell.npoint_window import NPointWindow

    res = NPointStatistics().compute(_field(_labels(128)), _params(boundary="both", r_max=32, pairs=10_000))
    window = NPointWindow(res)
    qtbot.addWidget(window)
    window.show()
    assert {name for name in window.plots} == {"S2", "cuts", "chords", "C2", "enc2", "encN"}
    assert all(len(window.plots[name].listDataItems()) >= 1 for name in ("S2", "cuts", "chords", "C2"))
    assert window.note.text().startswith("phase 1: φ") and window.figure_record()["window"] == "npoint_statistics"
    window.set_result({})
    assert window.note.text().startswith("no n-point statistics")


def test_the_c2_panel_draws_s2_at_the_ring_radius_the_s2_panel_uses(qtbot):
    from dynamix.shell.npoint_window import NPointWindow

    res = NPointStatistics().compute(_field(_labels(96)), _params(r_max=16, pairs=5_000, three_point="off"))
    window = NPointWindow(res)
    qtbot.addWidget(window)
    s2 = next(item for item in window.plots["S2"].listDataItems() if item.name() == "S₂ aperiodic")
    c2 = next(item for item in window.plots["C2"].listDataItems() if item.name() == "S₂")
    np.testing.assert_allclose(c2.xData, s2.xData)
    np.testing.assert_allclose(c2.yData, s2.yData)


def test_the_reading_and_the_window_name_the_boundary_rule_of_the_clusters(qtbot):
    """A band across the width: under the periodic boundary it wraps the torus, under the aperiodic one it
    spans the field between two edges."""
    from dynamix.shell.npoint_window import NPointWindow

    band = np.zeros((64, 96))
    band[20:26] = 1.0
    dev = NPointStatistics()
    torus = dev.compute(_field(band), _params(boundary="periodic", r_max=16, pairs=2000, three_point="off"))
    free = dev.compute(_field(band), _params(boundary="aperiodic", r_max=16, pairs=2000, three_point="off"))
    assert "1 clusters, largest 9.4%, wraps" in dev.reading(torus, _params(boundary="periodic"))
    assert "1 clusters, largest 9.4%, spans" in dev.reading(free, _params())
    window = NPointWindow(torus)
    qtbot.addWidget(window)
    assert "largest 9.4%, wraps the torus (clusters of the torus)" in window.note.text()
    window.set_result(free)
    assert "largest 9.4%, spans the field" in window.note.text() and "torus" not in window.note.text()


def test_the_window_reads_lengths_in_the_fields_unit_when_given_the_conversion(qtbot):
    """Given the main window's pixel-to-length conversion, the lags, the chord lengths and the
    record read in the field's unit and the chord density stays a density in that unit; the
    switch returns everything to pixels; a window built without the conversion stays in pixels."""
    from dynamix.shell.npoint_window import NPointWindow

    def first(window, panel, word=""):
        return next(item for item in window.plots[panel].listDataItems() if word in (item.name() or ""))

    res = NPointStatistics().compute(_field(_labels(128)), _params(boundary="both", r_max=32, pairs=10_000))
    plain = NPointWindow(res)
    qtbot.addWidget(plain)
    assert plain.plots["S2"].getAxis("bottom").labelText == "r (px)" and not plain.physical_check.isEnabled()
    assert plain.figure_record()["length_unit"] == "px"
    window = NPointWindow(res, physical=lambda length_px: (0.5 * length_px, "μm"))
    qtbot.addWidget(window)
    assert window.physical_check.isEnabled() and window.physical_check.isChecked()
    for panel in ("S2", "cuts", "C2"):
        np.testing.assert_allclose(first(window, panel).xData, 0.5 * first(plain, panel).xData)
        assert window.plots[panel].getAxis("bottom").labelText == "r (μm)"
    chord, chord_px = first(window, "chords", "chords along"), first(plain, "chords", "chords along")
    np.testing.assert_allclose(chord.xData, 0.5 * chord_px.xData)
    np.testing.assert_allclose(chord.yData, chord_px.yData / 0.5)
    assert window.plots["chords"].getAxis("bottom").labelText == "ℓ (μm)"
    assert " px" not in window.note.text() and " px" not in chord.name()
    record = window.figure_record()
    assert record["length_unit"] == "μm" and record["unit_per_px"] == pytest.approx(0.5)
    window.physical_check.setChecked(False)
    np.testing.assert_allclose(first(window, "S2").xData, first(plain, "S2").xData)
    assert window.plots["S2"].getAxis("bottom").labelText == "r (px)"
    assert window.figure_record()["length_unit"] == "px"


def test_the_main_window_enables_its_button_on_an_npoint_result(qtbot, clean_registry):
    from dynamix.shell.main_window import MainWindow

    win = MainWindow(steps=())
    qtbot.addWidget(win)
    assert not win._npoint_button.isEnabled()
    res = NPointStatistics().compute(_field(_labels(96)), _params(r_max=16, pairs=5_000, three_point="off"))
    win._active_result = res
    win._refresh_npoint_button()
    assert win._npoint_button.isEnabled()
    win._on_npoint_button_clicked()
    assert win._npoint_window is not None and win._npoint_window.isVisible()
    qtbot.addWidget(win._npoint_window)


def test_encore_takes_the_lag_the_statistics_reach_and_the_record_names_it(monkeypatch):
    """r max is capped at half the shorter side: encore bins out to the same lag, where the
    periodic pair count beyond the box is short, and the record names the lag computed."""
    from dynamix.core import encore_backend as E

    seen = {}

    def fake_npcf(labels, mask, phase, **kw):
        seen.update(kw)
        return {"available": False, "reason": "stand-in"}

    monkeypatch.setattr(E, "npcf", fake_npcf)
    res = NPointStatistics().compute(_field(_labels(64)), _params(three_point="off", pairs=2_000, encore=True))
    assert _params()["r_max"] > 32 and res["r_max"] == 32
    assert seen["rmax"] == 32.0 and res["record"]["r_max"] == 32


@pytest.mark.parametrize("over", [{}, {"input": "values"}])
def test_the_provenance_record_names_the_lag_the_statistics_reached(clean_registry, tmp_path, over):
    """The knob asks 256 px; a 64-px field holds the lag to 32, on labels and on values alike, and
    the record's method report says so beside the knob."""
    from tests.test_binarize import _method_reports

    params = _params(three_point="off", clusters=False, **over)
    res, (report,) = _method_reports([("npoint_statistics", params)], _field(_labels(64)), tmp_path)
    assert params["r_max"] == 256 and res["r_max"] == 32 and report == {"r_max": 32}


def test_the_provenance_record_names_the_lag_and_the_catalog_handed_to_encore(clean_registry, tmp_path,
                                                                            monkeypatch):
    """encore's own radii and the catalog's size as drawn; its binary's place, command lines and
    timings stay out of the record."""
    from dynamix.core import encore_backend as E
    from tests.test_binarize import _method_reports

    def fake_npcf(labels, mask, phase, **kw):
        return {"available": True, "root": "/opt/encore", "phase": phase, "n_points": 300, "orders": (2,),
                "rmin": kw["rmin"], "rmax": kw["rmax"], "nside": 32, "precision": kw["precision"],
                "estimators": {}, "timings": {"aperiodic": {"data": 0.25}}, "commands": ["/opt/encore/encore -in d"],
                "warnings": []}

    monkeypatch.setattr(E, "npcf", fake_npcf)
    params = _params(three_point="off", clusters=False, encore=True)
    res, (report,) = _method_reports([("npoint_statistics", params)], _field(_labels(64)), tmp_path)
    assert report == {"r_max": 32, "encore": {"rmax": 32.0, "n_points": 300}}


def test_a_phase_the_field_does_not_hold_is_refused_by_name():
    with pytest.raises(ValueError, match="phase 2: the field holds the phases 0 … 1"):
        NPointStatistics().compute(_field(_labels(64)), _params(phase=2, r_max=8, three_point="off", pairs=1_000))


def test_a_reopened_or_closed_npoint_window_is_released(qtbot, clean_registry):
    from PySide6 import QtCore
    from shiboken6 import isValid

    from dynamix.shell.main_window import MainWindow

    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win._active_result = NPointStatistics().compute(_field(_labels(96)),
                                                    _params(r_max=16, pairs=5_000, three_point="off"))
    win._on_npoint_button_clicked()
    first = win._npoint_window
    win._on_npoint_button_clicked()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert not isValid(first) and isValid(win._npoint_window)

    second = win._npoint_window
    second.close()
    win._refresh_npoint_button()                                    # what a landing calls
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert win._npoint_window is None and not isValid(second)


def test_the_encore_switch_rides_the_backend_and_the_window_draws_its_panels(qtbot, monkeypatch):
    """With ``encore`` on, the analyzer calls the backend with the tool's phase, orders, lags and
    estimator, keeps its answer under ``encore`` and in the record, says so in the reading, and the
    window fills the two encore panels; off, the knobs are inactive and the panels say so."""
    from dynamix.core import encore_backend as E
    from dynamix.shell.npoint_window import NPointWindow

    seen = {}

    def fake_npcf(labels, mask, phase, **kw):
        seen.update(kw, phase=phase, shape=labels.shape)
        r = np.array([7.0, 17.0, 27.0])
        est = {"orders": {2: {"nbin": 3, "rmin": 2.0, "rmax": 32.0, "counts": np.array([3.0, 2.0, 1.0])},
                          3: {"ell": np.array([[0], [1]]), "values": np.array([[1.0, 2.0], [0.5, 0.4]]),
                              "bin_rows": np.zeros((2, 2), int), "nbin": 3}},
               "xi0": np.array([0.4, 0.0, -0.1]), "r": r, "edge_correction": "stand-in", "box": None}
        return {"available": True, "orders": (2, 3), "n_points": 123, "rmin": 2.0, "rmax": 32.0, "nside": 8,
                "precision": "cpu", "root": "/nowhere", "estimators": {"aperiodic": est},
                "timings": {"aperiodic": {"data": 0.5, "rand": 0.4}}, "commands": ["encore-cpu -in data.txt"],
                "warnings": []}

    monkeypatch.setattr(E, "npcf", fake_npcf)
    dev = NPointStatistics()
    off = _params(r_max=16, three_point="off", pairs=5_000)
    assert {"encore_orders", "encore_points", "encore_randoms", "encore_precision", "encore_rmin"} <= dev.inactive_params(off)
    res = dev.compute(_field(_labels(96)), _params(r_max=32, three_point="off", pairs=5_000, encore=True,
                                                     encore_orders="2, 3", encore_points=2_000))
    assert seen["phase"] == 1 and seen["orders"] == [2, 3] and seen["rmax"] == 32.0 and seen["n_points"] == 2000
    assert seen["boundary"] == "aperiodic" and res["encore"]["available"] and res["record"]["encore"]["n_points"] == 123
    assert "encore 2,3PCF on 123 points in 0.9 s" in dev.reading(res, _params())
    window = NPointWindow(res)
    qtbot.addWidget(window)
    assert len(window.plots["enc2"].listDataItems()) >= 1 and len(window.plots["encN"].listDataItems()) >= 1
    assert window.figure_record()["encore"]["orders"] == (2, 3)
    plain = dev.compute(_field(_labels(96)), off)
    window.set_result(plain)
    assert "off" in window.plots["enc2"].titleLabel.text


def test_values_are_read_as_they_are_with_the_statistics_of_a_set_off():
    dev = NPointStatistics()
    field = _field(np.random.default_rng(0).normal(size=(64, 64)).cumsum(0))
    params = _params(input="values", boundary="both", r_max=16, pairs=5_000)
    res = dev.compute(field, params)
    assert res["input"] == "values" and list(res["S2"]) == ["periodic", "aperiodic"] and "equilateral" in res["S3"]
    assert not {"phi", "phase", "chords", "lineal", "C2", "raster_out"} & set(res) and res["encore"] is None
    np.testing.assert_array_equal(res["L"], res["S2"]["periodic"]["iso"])     # the Curve contract: ρ(r)
    assert res["r"][0] == 0 and res["L"][0] == pytest.approx(1.0) and res["_shape"] == (64, 64)
    assert res["record"]["input"] == "values" and res["record"]["std"] == pytest.approx(float(np.std(field.values)))
    reading = dev.reading(res, params)
    assert reading.startswith("values: mean ") and "φ" not in reading
    assert [c.name for c in dev.curves(res, field, params)] == ["ρ periodic", "ρ aperiodic", "C₃ equilateral"]
    off = dev.inactive_params(params)
    assert {"phase", "chords", "clusters", "quantum", "encore", "encore_orders"} <= off
    assert not {"pairs", "seed", "input"} & off
    assert {"pairs", "seed"} <= dev.inactive_params(_params(input="values", three_point="off"))


def test_the_window_names_the_correlation_and_the_third_moment_under_values(qtbot):
    from dynamix.shell.npoint_window import NPointWindow

    field = _field(np.random.default_rng(0).normal(size=(64, 64)).cumsum(0))
    res = NPointStatistics().compute(field, _params(input="values", r_max=16, pairs=5_000))
    window = NPointWindow(res)
    qtbot.addWidget(window)
    window.show()

    def names(plot):
        return [item.name() for item in window.plots[plot].listDataItems()]

    assert names("S2") == ["ρ aperiodic"] and names("C2") == ["ρ", "C₃ equilateral"] and names("chords") == []
    assert window.plots["S2"].titleLabel.text == "correlation ρ(r)"
    assert window.note.text().startswith("values: mean ") and window.figure_record()["input"] == "values"
    window.set_result(NPointStatistics().compute(_field(_labels(128)), _params(r_max=16, pairs=5_000)))
    assert names("S2")[0] == "S₂ aperiodic" and window.plots["S2"].titleLabel.text == "S₂(r) and χ(r)/χ(0)"
    assert window.note.text().startswith("phase 1: φ") and window.figure_record()["input"] == "labels"


def test_a_run_tells_its_stage_under_the_tools_name_and_the_time_left_at_its_pace(monkeypatch):
    """The window's strip shows what the tool reports: the stage, and once a second has passed the
    time left at the pace so far. With encore on, the statistics are the first half of the run and
    no time is named, encore having no estimate."""
    import re

    from dynamix.core import encore_backend as E
    from dynamix.devices import npoint_statistics as module

    clock = iter(range(0, 10_000, 2))                   # two seconds pass between any two readings
    monkeypatch.setattr(module.time, "perf_counter", lambda: float(next(clock)))
    seen = []
    tell = lambda text, share: seen.append((text, share))    # noqa: E731
    dev = NPointStatistics()
    dev.compute(_field(_labels(96)), _params(r_max=16, pairs=2_000), progress=tell)
    assert all(text.startswith("N-point: ") for text, _ in seen)
    assert seen[0][0] == "N-point: S₂ aperiodic" and seen[0][1] == 0.0          # nothing behind it yet
    assert all(re.fullmatch(r"N-point: .+, about \d+ s left", text) for text, _ in seen[1:])
    assert seen[-1][0].startswith("N-point: S₃ equilateral") and seen[-1][1] < 1.0
    seen.clear()
    dev.compute(_field(np.random.default_rng(0).standard_normal((64, 64))),
                _params(input="values", r_max=16, pairs=2_000, three_point="off"), progress=tell)
    assert seen == [("N-point: ρ aperiodic", 0.0)]
    seen.clear()
    monkeypatch.setattr(E, "npcf", lambda *a, **k: {"available": False, "reason": "stand-in", "warnings": []})
    dev.compute(_field(_labels(96)), _params(r_max=16, pairs=2_000, encore=True), progress=tell)
    assert seen[-1] == ("N-point: encore multipoles", 0.5)
    assert all(share <= 0.5 and "left" not in text for text, share in seen)


def test_the_strip_names_the_stage_while_the_tool_runs(qtbot, clean_registry):
    """A run through the main window puts the tool's stages on its strip, where the last run's time
    stood until the landing."""
    from conftest import make_field
    from dynamix.devices import register_builtin_devices
    from dynamix.shell.main_window import MainWindow

    register_builtin_devices()
    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win._auto_run_action.setChecked(True)
    win.show()
    win.load_field(make_field(shape=(64, 64)), "mem:x")
    shown = []
    set_reading = win._set_compute_reading
    win._set_compute_reading = lambda text: (shown.append(text), set_reading(text))[1]
    desc = [{"device": "npoint_statistics", "params": _params(input="values", r_max=16, pairs=2_000)}]
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win.strips.set_steps(desc, field=win.field)
        win._on_chain_edited(desc)
        qtbot.wait(30)
    qtbot.waitUntil(lambda: win._thread is None, timeout=60000)
    assert any(text.startswith("N-point: ρ aperiodic") for text in shown)
    assert any(text.startswith("N-point: C₃ equilateral") for text in shown)
