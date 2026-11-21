# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The recurrence scope and its place in the main window: a window keyed on a result's
``recurrence`` entry and fed at every landing, whose marks set the tool's knobs; the Curves button
reachable for a result that carries curves alone; the Transect panel handing a line to a tool that
reads one."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from dynamix.model.contracts import CURVE, FIELD
from dynamix.model.param import Param, ParamKind

MEASURES = ("RR", "DET", "L", "L_max", "DIV", "ENTR", "LAM", "TT", "V_max", "V_ENTR", "TREND", "N_rec")


def recurrence_result(m=3, delay=10, fit=(0.05, 0.5), line=((0.0, 5.0), (79.0, 5.0)), n_samples=80):
    """A result as a line-reading recurrence tool lands it, built by hand."""
    s = np.arange(float(n_samples))
    x = np.sin(s / 6.0)
    x[30] = np.nan
    n = n_samples - (m - 1) * delay
    matrix = (np.abs(np.subtract.outer(np.arange(n), np.arange(n))) % 12 < 2).astype(np.uint8)
    portrait = np.stack([x[k * delay:k * delay + n] for k in range(min(m, 3))], axis=-1).astype(np.float32)
    starts = np.arange(0, n - 16 + 1, 8)
    strips = {name: np.linspace(0.2, 0.9, starts.size) + 0.01 * k for k, name in enumerate(MEASURES)}
    lags, dims, radii = np.arange(21.0), np.arange(1.0, 11.0), np.geomspace(0.002, 2.0, 40)
    sums = np.clip(np.vstack([(radii / 2.0) ** min(d, 2.0) for d in dims]), 0.0, 1.0)
    sums[9, :5] = 0.0                                                # an empty start, as at a high dimension
    dimension = np.minimum(dims, 2.0)
    dimension[9] = np.nan
    sigma = 0.7
    return {
        "r": s, "L": x,
        "recurrence": {
            "line": line, "s": s, "x": x, "m": m, "delay": delay, "norm": "euclidean", "theiler": (m - 1) * delay,
            "radius": 0.25, "matrix": matrix, "portrait": portrait, "window": 16,
            "measures": dict(zip(MEASURES, (0.05, 0.9, 7.5, 40.0, 0.025, 2.1, 0.8, 3.2, 9.0, 1.1, -0.2, 300.0))),
            "strips": {"s": s[starts] + 7.5, **strips},
            "mutual_information": {"lag": lags, "value": 1.0 / (1.0 + lags) + 0.02 * np.cos(lags), "first_minimum": 4},
            "autocorrelation": {"lag": lags, "value": np.cos(lags / 6.0), "first_zero": 10},
            "false_neighbours": {"m": dims, "fraction": np.maximum(0.9 - 0.45 * (dims - 1), 0.0)},
            "correlation": {"radius": radii, "sums": sums, "slopes": np.zeros_like(sums), "m": dims,
                            "dimension": dimension, "error": np.full(10, 0.03),
                            "fit": (fit[0] * sigma, fit[1] * sigma), "sigma": sigma},
        },
        "record": {"line": [list(line[0]), list(line[1])]}, "warnings": ["1 of 80 samples on the line are invalid"],
        "_shape": (11, 80),
    }


def curves_of(plot):
    return [item for item in plot.listDataItems()]


def test_the_scope_draws_its_panels_from_the_result(qtbot):
    from dynamix.shell.recurrence_window import STRIPS, RecurrenceWindow

    res = recurrence_result()
    window = RecurrenceWindow(res)
    qtbot.addWidget(window)
    assert set(window.plots) == {"portrait", "matrix", "delay", "neighbours", "series", "strip", "sums", "dimension"}
    assert all(key in MEASURES for key in STRIPS)
    np.testing.assert_array_equal(curves_of(window.plots["series"])[0].yData, res["L"])
    images = [i for i in window.plots["matrix"].items if hasattr(i, "image")]
    assert len(images) == 1 and images[0].image.shape == (60, 60)
    rect = images[0].mapRectToParent(images[0].boundingRect())
    assert (rect.left(), rect.right()) == pytest.approx((-0.5, 59.5))  # vector i sits at its start sample
    portrait = curves_of(window.plots["portrait"])[0]
    np.testing.assert_allclose(portrait.yData, res["recurrence"]["portrait"][:, 1])
    assert len(curves_of(window.plots["delay"])) == 2 and len(curves_of(window.plots["sums"])) == 10
    assert window.delay_line.value() == 10 and [line.value() for line in window.embedding_lines] == [3, 3]
    np.testing.assert_allclose(window.fit_region.getRegion(), np.log10([0.035, 0.35]))
    assert curves_of(window.plots["dimension"])[0].xData.size == 9      # the NaN dimension is left out
    assert images[0].image.max() == 255 and images[0].lut.shape == (256, 3)       # shades, for a downsampled view
    for wanted in ("Embedding 3", "Delay 10 px", "60 vectors", "radius 0.25", "RR 0.050", "DET 0.900",
                   "strip window 16 px", "Theiler 20 px", "D₂ 2.00 ± 0.03 at m 3", "1 of 80 samples"):
        assert wanted in window.note.text()
    assert not window.delay_line.movable and window.plots["series"].getAxis("bottom").labelText == "distance (px)"

    strip = curves_of(window.plots["strip"])[0]
    np.testing.assert_allclose(strip.yData, res["recurrence"]["strips"]["DET"])
    window.strip_combo.setCurrentIndex(window.strip_combo.findData("LAM"))
    np.testing.assert_allclose(curves_of(window.plots["strip"])[0].yData, res["recurrence"]["strips"]["LAM"])
    assert window.plots["strip"].titleLabel.text == "laminarity along the line"
    window.portrait_combo.setCurrentIndex(2)                         # coordinates 2 and 3
    np.testing.assert_allclose(curves_of(window.plots["portrait"])[0].xData, res["recurrence"]["portrait"][:, 1])
    record = window.figure_record()
    assert (record["embedding"], record["delay"], record["strip"], record["length_unit"]) == (3, 10, "LAM", "px")

    window.set_result(recurrence_result(m=2, delay=4))               # two coordinates: the pair falls back
    np.testing.assert_allclose(curves_of(window.plots["portrait"])[0].xData,
                               recurrence_result(m=2, delay=4)["recurrence"]["portrait"][:, 0])
    window.set_result(recurrence_result(m=1, delay=4))
    assert not curves_of(window.plots["portrait"]) and "needs Embedding 2" in window.plots["portrait"].titleLabel.text
    window.set_result({})
    assert window.note.text() == "no recurrence result on the active layer" and not curves_of(window.plots["series"])


def test_a_dragged_mark_sends_its_knob_and_a_fed_result_sends_nothing(qtbot):
    from dynamix.shell.recurrence_window import RecurrenceWindow

    sent = []
    window = RecurrenceWindow(recurrence_result(), set_params=sent.append)
    qtbot.addWidget(window)
    assert window.delay_line.movable and sent == []
    window.set_result(recurrence_result(m=4, delay=6, fit=(0.1, 0.4)))    # the marks move with the result
    assert sent == [] and window.delay_line.value() == 6 and window.embedding_lines[1].value() == 4

    def drag(line, to):
        line.setValue(to)
        line.sigPositionChangeFinished.emit(line)

    drag(window.delay_line, 8.4)
    assert sent == [{"delay": 8}]
    drag(window.delay_line, 6.3)                                    # the value it already has: back onto it
    assert sent == [{"delay": 8}] and window.delay_line.value() == 6
    drag(window.delay_line, -3.0)
    assert sent[-1] == {"delay": 1}
    drag(window.embedding_lines[0], 2.2)
    drag(window.embedding_lines[1], 40.0)
    assert sent[-2:] == [{"embedding": 2}, {"embedding": 10}]
    window.fit_region.setRegion((np.log10(0.07), np.log10(0.7)))    # radii; σ is 0.7
    assert sent[-1] == {"fit_lo": pytest.approx(0.1), "fit_hi": pytest.approx(1.0)}


def test_distances_and_lags_are_drawn_in_the_fields_unit(qtbot):
    from dynamix.shell.recurrence_window import RecurrenceWindow

    sent = []
    window = RecurrenceWindow(recurrence_result(), physical=lambda px: (0.5 * px, "μm"), set_params=sent.append)
    qtbot.addWidget(window)
    assert window.physical_check.isEnabled() and window.physical_check.isChecked()
    np.testing.assert_allclose(curves_of(window.plots["series"])[0].xData, 0.5 * np.arange(80.0))
    for panel, label in (("series", "distance (μm)"), ("strip", "distance (μm)"), ("delay", "delay (μm)")):
        assert window.plots[panel].getAxis("bottom").labelText == label
    assert window.delay_line.value() == pytest.approx(5.0)          # 10 px
    window.delay_line.setValue(3.6)                                 # 7.2 px
    window.delay_line.sigPositionChangeFinished.emit(window.delay_line)
    assert sent == [{"delay": 7}]
    assert window.figure_record()["unit_per_px"] == pytest.approx(0.5)
    window.physical_check.setChecked(False)
    assert window.delay_line.value() == 10 and window.plots["series"].getAxis("bottom").labelText == "distance (px)"


class LineTool:
    """A stand-in for a pack's line-reading analyzer: a Line choice with four end-point knobs, the
    knobs the scope's marks set, a recurrence entry in its result and one curve."""

    name = "line_tool"
    label = "Line tool"
    families = ("Labs",)
    role = "primary"
    consumes = ((FIELD,),)
    produces = frozenset({CURVE})
    line_params = ("ax", "ay", "bx", "by")
    line_choice = ("line", "end points")
    params = (
        Param("line", ParamKind.CHOICE, default="middle row", choices=("middle row", "end points")),
        *(Param(name, ParamKind.FLOAT, default=0.0, min=-1e7, max=1e7, active_when=("line", ("end points",)))
          for name in ("ax", "ay", "bx", "by")),
        Param("embedding", ParamKind.INT, default=3, min=1, max=10),
        Param("delay", ParamKind.INT, default=10, min=1, max=30),
        Param("fit_lo", ParamKind.FLOAT, default=0.05, min=1e-4, max=100.0),
        Param("fit_hi", ParamKind.FLOAT, default=0.5, min=1e-4, max=100.0),
    )

    def compute(self, field, params: dict, *, progress=None) -> dict:
        line = ((params["ax"], params["ay"]), (params["bx"], params["by"])) if params["line"] == "end points" \
            else ((0.0, 5.0), (79.0, 5.0))
        return recurrence_result(int(params["embedding"]), int(params["delay"]),
                                 (float(params["fit_lo"]), float(params["fit_hi"])), line)

    def curves(self, result, field, params: dict) -> list:
        from dynamix.model.curves import Curve

        return [Curve("the line", result["r"], result["L"])] if isinstance(result, dict) and "L" in result else []

    def cache_key(self, source_id: str, params: dict) -> str:
        from dynamix.engine.cache import cache_key
        from dynamix.model.device import keyed_params

        return cache_key(self.name, source_id, keyed_params(self, params))


class CurveOnly(LineTool):
    """A tool whose result carries a curve and nothing a spectrum, figure or scope button reads."""

    name = "curve_only"
    label = "Curve only"
    line_params = None

    def compute(self, field, params: dict, *, progress=None) -> dict:
        return {"r": np.arange(8.0), "L": np.arange(8.0) ** 2, "_shape": (64, 56)}


@pytest.fixture
def window(qtbot, clean_registry):
    """A main window showing a field, with the two stand-in tools registered and auto-run on."""
    from conftest import make_field
    from dynamix.model.device import register_device
    from dynamix.shell.main_window import MainWindow

    register_device(LineTool())
    register_device(CurveOnly())
    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win._auto_run_action.setChecked(True)
    win.show()
    win.load_field(make_field(), "mem:x")

    def land(device):
        win.add_device(device)
        qtbot.waitUntil(lambda: win._thread is None and bool(win._active_result), timeout=60000)

    def settle():
        qtbot.waitUntil(lambda: win._thread is None and win.layer.layer_id not in win._pending_layers, timeout=60000)

    win.land, win.settle = land, settle
    return win


def test_a_result_that_carries_curves_alone_shows_the_curves_button(window):
    win = window
    assert not win._curves_button.isVisibleTo(win)                  # a bare field: the section is hidden
    win.land("curve_only")
    assert set(win._active_result) >= {"r", "L"} and "recurrence" not in win._active_result
    assert win._curves_button.isEnabled() and win._curves_button.isVisibleTo(win)
    assert not win._spectrum_button.isVisibleTo(win)                # its own section: no spectrum button shows
    assert not win._recurrence_button.isVisibleTo(win) and not win._recurrence_button.isEnabled()
    assert not win._transect_panel._send_button.isEnabled()


def test_the_scope_opens_on_a_recurrence_result_and_follows_the_knobs(window, qtbot):
    win = window
    assert not win._recurrence_button.isEnabled()
    win.land("line_tool")
    assert win._recurrence_button.isEnabled() and win._recurrence_button.isVisibleTo(win)
    assert win._curves_button.isVisibleTo(win)
    win._on_recurrence_button_clicked()
    scope = win._recurrence_window
    qtbot.addWidget(scope)
    assert scope.isVisible() and scope.delay_line.movable and scope.delay_line.value() == 10

    win.strips.strip(0)._on_control_changed("delay", 7)             # the knob in the rack
    win.settle()
    assert win._recurrence_window is scope and scope.isVisible()    # fed, the same window
    assert win._active_result["recurrence"]["delay"] == 7 and scope.delay_line.value() == 7

    scope.embedding_lines[0].setValue(4.8)                          # a mark in the scope
    scope.embedding_lines[0].sigPositionChangeFinished.emit(scope.embedding_lines[0])
    win.settle()
    assert win._params[0]["embedding"] == 5 and win.strips.strip(0).controls["embedding"]._value == 5
    assert win._active_result["recurrence"]["m"] == 5 and scope.embedding_lines[1].value() == 5


def test_a_scope_gesture_is_its_own_run_under_manual_run(window, qtbot):
    win = window
    win.land("line_tool")
    win._auto_run_action.setChecked(False)
    win.strips.strip(0)._on_control_changed("delay", 12)            # a knob: waits for Run
    assert win.layer.layer_id in win._pending_layers and win._active_result["recurrence"]["delay"] == 10
    win._set_tool_params({"fit_lo": 0.1, "fit_hi": 0.9, "not_a_knob": 1})
    win.settle()
    rec = win._active_result["recurrence"]
    assert rec["delay"] == 12 and rec["correlation"]["fit"] == pytest.approx((0.07, 0.63))
    assert (win._params[0]["fit_lo"], win._params[0]["fit_hi"]) == (0.1, 0.9) and "not_a_knob" not in win._params[0]
    assert win._status_message == "Line tool: fit_lo = 0.1, fit_hi = 0.9"   # the pending notice is replaced


def test_the_transect_panel_sends_its_line_to_a_tool_that_reads_one(window, qtbot):
    win = window
    panel = win._transect_panel
    win.land("line_tool")
    assert panel._send_button.isEnabled() and "Line tool" in panel._send_button.toolTip()
    panel.add_record((3.0, 4.5), (41.25, 30.0))
    panel._list.setCurrentRow(0)
    qtbot.mouseClick(panel._send_button, QtCore.Qt.MouseButton.LeftButton)
    win.settle()
    values = win._params[0]
    assert values["line"] == "end points"
    assert [values[k] for k in ("ax", "ay", "bx", "by")] == [3.0, 4.5, 41.25, 30.0]
    assert win._active_result["recurrence"]["line"] == ((3.0, 4.5), (41.25, 30.0))
    assert win.strips.strip(0).controls["ax"].isEnabled()           # the end-point knobs came alive
    assert isinstance(win.strips.strip(0), QtWidgets.QWidget)
