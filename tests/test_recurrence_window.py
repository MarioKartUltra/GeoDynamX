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


class PointTool(CurveOnly):
    """A stand-in for a tool that reads a pixel: the two knobs a click on the map fills."""

    name = "point_tool"
    label = "Point tool"
    point_params = ("px", "py")
    params = (Param("px", ParamKind.INT, default=-1, min=-1, max=10 ** 6),
              Param("py", ParamKind.INT, default=-1, min=-1, max=10 ** 6))

    def compute(self, field, params: dict, *, progress=None) -> dict:
        return {"r": np.arange(8.0), "L": np.arange(8.0), "pixel": (params["px"], params["py"]),
                "_shape": tuple(np.shape(field.values)[:2])}


class AskingTool(CurveOnly):
    """A stand-in for a tool that names what a run will take: a question above 5 units of
    ``size``, on the pixels it is to run on."""

    name = "asking_tool"
    label = "Asking tool"
    params = (Param("size", ParamKind.INT, default=1, min=1, max=100),
              Param("other", ParamKind.INT, default=0, min=0, max=9))

    def confirm(self, shape, params: dict):
        size = int(params["size"])
        return f"{size} units on {shape[1]} × {shape[0]} pixels. Continue?" if size > 5 else None

    def compute(self, field, params: dict, *, progress=None) -> dict:
        return {"r": np.arange(8.0), "L": np.arange(8.0), "size": params["size"],
                "_shape": tuple(np.shape(field.values)[:2])}


class PlainCurve(CurveOnly):
    """A curve-only tool that joins the layer's chain where it is dropped."""

    name = "plain_curve"
    label = "Plain curve"
    role = None


class PointStage:
    """A stand-in for a field stage that reads a pixel: the field with that pixel's value taken off."""

    name = "point_stage"
    label = "Point stage"
    families = ("Labs",)
    consumes = ((FIELD,),)
    produces = (FIELD,)
    field_stage = True
    point_params = ("px", "py")
    params = PointTool.params

    def compute(self, field, params: dict, *, progress=None):
        import dataclasses

        values = np.asarray(field.values, dtype=np.float64)
        return dataclasses.replace(field, values=values - values[max(params["py"], 0), max(params["px"], 0)],
                                   name=f"{field.name}+point{params['px']}_{params['py']}")

    def reading(self, result, params: dict) -> str:
        name = getattr(result, "name", "")
        return f"pixel {name.split('+point')[1]}" if "+point" in name else ""

    cache_key = LineTool.cache_key


@pytest.fixture
def window(qtbot, clean_registry):
    """A main window showing a field, with the stand-in tools registered and auto-run on."""
    from conftest import make_field
    from dynamix.model.device import register_device
    from dynamix.shell.main_window import MainWindow

    register_device(LineTool())
    register_device(CurveOnly())
    register_device(PointTool())
    register_device(PointStage())
    register_device(PlainCurve())
    register_device(AskingTool())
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


def test_a_scope_mark_dragged_past_a_knobs_range_sets_the_knob_to_its_bound(window, qtbot):
    win = window
    win.land("line_tool")
    win._on_recurrence_button_clicked()
    scope = win._recurrence_window
    qtbot.addWidget(scope)

    scope.delay_line.setValue(45.0)                                 # Delay's max is 30
    scope.delay_line.sigPositionChangeFinished.emit(scope.delay_line)
    win.settle()
    assert win._params[0]["delay"] == 30 and win._active_result["recurrence"]["delay"] == 30

    scope.fit_region.setRegion((np.log10(5e-5), np.log10(0.3)))     # radii; σ is 0.7, fit_lo's min 1e-4
    win.settle()
    assert (win._params[0]["fit_lo"], win._params[0]["fit_hi"]) == (1e-4, 0.429)

    win.strips.strip(0)._on_control_changed("delay", 7)             # the rack after the gestures
    win.settle()
    assert win._active_result["recurrence"]["delay"] == 7


def test_a_field_stage_landing_feeds_the_scope_and_turns_its_button_off(window, qtbot):
    win = window
    dataset = win.layer.layer_id
    win.add_device("point_stage")                                   # the dataset's chain ends on a field stage
    win.settle()
    win.land("line_tool")
    win._on_recurrence_button_clicked()
    scope = win._recurrence_window
    qtbot.addWidget(scope)

    win.layer_list.select_layer(dataset)
    win.settle()

    assert win._active_result == {} and scope.isVisible()
    assert scope.note.text() == "no recurrence result on the active layer"
    assert not win._recurrence_button.isEnabled()


def test_a_reopened_or_closed_scope_is_released(window, qtbot):
    from shiboken6 import isValid

    win = window
    win.land("line_tool")
    win._on_recurrence_button_clicked()
    first = win._recurrence_window
    win._on_recurrence_button_clicked()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert not isValid(first) and isValid(win._recurrence_window)

    second = win._recurrence_window
    second.close()
    win.strips.strip(0)._on_control_changed("delay", 7)             # the next landing
    win.settle()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert win._recurrence_window is None and not isValid(second)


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


def test_a_click_on_the_map_moves_the_pixel_of_a_tool_that_reads_one(window, qtbot):
    win = window
    win.canvas.pixelClicked.emit(12.4, 7.6)                         # no tool reads a pixel: nothing happens
    assert win.layer.layer_id not in win._pending_layers and win._thread is None
    win.land("point_tool")
    assert win._active_result["pixel"] == (-1, -1)
    win.canvas.pixelClicked.emit(12.4, 7.6)
    win.settle()
    assert win._active_result["pixel"] == (12, 8) and win._params[-1]["px"] == 12
    assert win.strips.strip(len(win._names) - 1).controls["py"]._value == 8
    win.canvas.pixelClicked.emit(-3.0, 5.0)                         # off the field
    assert win._params[-1]["px"] == 12 and win.layer.layer_id not in win._pending_layers
    win._auto_run_action.setChecked(False)
    win.canvas.pixelClicked.emit(20.0, 21.0)                        # a click is its own Run
    win.settle()
    assert win._active_result["pixel"] == (20, 21)


def test_a_click_reaches_a_pixel_reading_stage_ahead_of_the_layers_last_tool(window, qtbot):
    from conftest import make_field
    from dynamix.shell.main_window import MainWindow

    win = MainWindow(steps=(("point_stage", {}), ("plain_curve", {})))
    qtbot.addWidget(win)
    win._auto_run_action.setChecked(True)
    win.show()
    win.load_field(make_field(), "mem:y")
    qtbot.waitUntil(lambda: win._thread is None and bool(win._active_result), timeout=60000)
    assert win._names == ["point_stage", "plain_curve"]
    win.canvas.pixelClicked.emit(30.2, 40.9)
    qtbot.waitUntil(lambda: win._thread is None and win.layer.layer_id not in win._pending_layers, timeout=60000)
    assert (win._params[0]["px"], win._params[0]["py"]) == (30, 41) and "px" not in win._params[1]
    assert win.strips.strip(0).controls["px"]._value == 30


def test_a_click_moves_the_pixel_of_a_stage_that_is_the_layers_only_tool(window, qtbot):
    win = window
    win.add_device("point_stage")
    win.settle()
    win.canvas.pixelClicked.emit(30.2, 40.9)
    win.settle()
    assert (win._params[0]["px"], win._params[0]["py"]) == (30, 41)
    assert win._active_field[1].name.endswith("+point30_41")
    assert win.strips.strip(0).reading_label.text() == "pixel 30_41"         # the stage's own reading, on its strip


def test_a_stage_that_ends_a_chain_shows_its_own_reading(window, qtbot):
    win = window
    win.add_device("binarize")
    win.settle()
    assert win._names == ["binarize"] and win._active_field is not None
    assert win.strips.strip(0).reading_label.text().startswith("divide ")


def test_a_transect_drawn_on_the_map_becomes_the_line_of_a_tool_that_reads_one(window, qtbot):
    win = window
    panel = win._transect_panel
    win.canvas.transectDrawn.emit((1.0, 2.0), (30.0, 20.0))        # no tool reads a line: the panel alone takes it
    assert len(panel.records()) == 1 and win.layer.layer_id not in win._pending_layers and win._thread is None
    win.land("line_tool")
    win.canvas.transectDrawn.emit((3.0, 4.5), (41.25, 30.0))
    win.settle()
    values = win._params[0]
    assert values["line"] == "end points" and [values[k] for k in ("ax", "ay", "bx", "by")] == [3.0, 4.5, 41.25, 30.0]
    assert win._active_result["recurrence"]["line"] == ((3.0, 4.5), (41.25, 30.0))
    assert len(panel.records()) == 2 and panel.selected_id() == panel.records()[-1].transect_id
    win._auto_run_action.setChecked(False)
    win.canvas.transectDrawn.emit((5.0, 6.0), (50.0, 40.0))        # a drawn line is its own Run
    win.settle()
    assert win._active_result["recurrence"]["line"] == ((5.0, 6.0), (50.0, 40.0))


REGION = {"roi_row": 8, "roi_col": 10, "roi_h": 40, "roi_w": 36, "boundary": "auto"}


def fork_region(win, monkeypatch):
    """Save REGION and fork it as a dataset of its own, drawn where the region lies on its source."""
    import dynamix.shell.main_window as mw

    class Accept:
        def __init__(self, **kw):
            pass

        def exec(self):
            return 1

        def choices(self):
            return {"name": "region", "bands": [0], "vectors": False, "nest": False, "temporary": True}

    monkeypatch.setattr(mw, "ForkDialog", Accept)
    win._on_roi_save(dict(REGION))
    win._on_fork_roi_requested(win.project.rois[-1].roi_id)
    assert win.field.values.shape == (40, 36) and win.canvas._base_off == (8, 10)


def test_a_click_on_a_forked_region_gives_the_tool_a_pixel_of_the_fork(window, qtbot, monkeypatch):
    win = window
    fork_region(win, monkeypatch)
    win.land("point_tool")
    win.canvas.pixelClicked.emit(10 + 12.4, 8 + 7.6)                # the map's coordinates are the source's pixels
    win.settle()
    assert win._active_result["pixel"] == (12, 8)
    for x, y in ((4.0, 20.0), (10 + 36.2, 20.0), (20.0, 3.0), (20.0, 8 + 40.2)):   # on the source, around the fork
        win.canvas.pixelClicked.emit(x, y)
        assert win._params[-1]["px"] == 12 and win.layer.layer_id not in win._pending_layers


def test_a_line_drawn_on_a_forked_region_is_given_in_the_forks_pixels(window, qtbot, monkeypatch):
    win = window
    fork_region(win, monkeypatch)
    win.land("line_tool")
    win.canvas.transectDrawn.emit((10 + 3.0, 8 + 4.5), (10 + 30.25, 8 + 30.0))
    win.settle()
    assert [win._params[0][k] for k in ("ax", "ay", "bx", "by")] == [3.0, 4.5, 30.25, 30.0]
    assert win._transect_panel.records()[-1].a == (13.0, 12.5)      # the panel keeps the map's coordinates


def test_a_line_drawn_across_a_saved_region_is_given_in_the_regions_pixels(window, qtbot):
    win = window
    win._on_roi_save(dict(REGION))
    win.land("line_tool")
    assert win.layer.tags.get("roi.window") == "8,10,40,36" and win._active_result["_roi"]["roi"] == (8, 10, 40, 36)
    win.canvas.transectDrawn.emit((10 + 3.0, 8 + 4.5), (10 + 30.25, 8 + 30.0))
    win.settle()
    assert [win._params[0][k] for k in ("ax", "ay", "bx", "by")] == [3.0, 4.5, 30.25, 30.0]


def test_a_tool_that_names_what_a_run_will_take_is_asked_at_the_edit(window, qtbot, monkeypatch):
    """A knob edit that changes the tool's question is put to the user first; a No puts the knob
    back and nothing runs, a Yes is the edit, and the same answer is never asked twice."""
    import dynamix.shell.main_window as mw

    win = window
    win.land("asking_tool")
    step = len(win._names) - 1
    box = win.strips.strip(step)
    ny, nx = win.field.values.shape[:2]
    asked, answer = [], [QtWidgets.QMessageBox.No]
    monkeypatch.setattr(mw.QtWidgets.QMessageBox, "question",
                        lambda parent, title, text, *rest: (asked.append((title, text)), answer[0])[1])
    box._on_control_changed("size", 4)                              # nothing to ask
    win.settle()
    assert asked == [] and win._active_result["size"] == 4
    box._on_control_changed("size", 50)
    assert asked == [("Asking tool", f"50 units on {nx} × {ny} pixels. Continue?")]
    assert win._params[step]["size"] == 4 and box._params["size"] == 4 and box.controls["size"]._value == 4
    assert win._thread is None and win.layer.layer_id not in win._pending_layers
    assert win._active_result["size"] == 4 and win.layer.chain.steps[-1].params["size"] == 4
    answer[0] = QtWidgets.QMessageBox.Yes
    box._on_control_changed("size", 50)
    win.settle()
    assert len(asked) == 2 and win._active_result["size"] == 50
    box._on_control_changed("other", 3)                             # the question has not changed
    win.settle()
    assert len(asked) == 2 and win._params[step]["other"] == 3
    box._on_control_changed("size", 60)                             # a new size is a new question
    win.settle()
    assert asked[2:] == [("Asking tool", f"60 units on {nx} × {ny} pixels. Continue?")]
    assert win._active_result["size"] == 60


def test_the_question_counts_the_pixels_of_the_region_the_tool_runs_on(window, qtbot, monkeypatch):
    import dynamix.shell.main_window as mw

    win = window
    fork_region(win, monkeypatch)
    win.land("asking_tool")
    asked = []
    monkeypatch.setattr(mw.QtWidgets.QMessageBox, "question",
                        lambda parent, title, text, *rest: (asked.append(text), QtWidgets.QMessageBox.Yes)[1])
    win.strips.strip(len(win._names) - 1)._on_control_changed("size", 9)
    win.settle()
    assert asked == ["9 units on 36 × 40 pixels. Continue?"]


def test_the_question_counts_the_pixels_of_a_saved_region(window, qtbot, monkeypatch):
    import dynamix.shell.main_window as mw

    win = window
    win._on_roi_save(dict(REGION))
    win.land("asking_tool")
    asked = []
    monkeypatch.setattr(mw.QtWidgets.QMessageBox, "question",
                        lambda parent, title, text, *rest: (asked.append(text), QtWidgets.QMessageBox.Yes)[1])
    win.strips.strip(len(win._names) - 1)._on_control_changed("size", 9)
    win.settle()
    assert asked == ["9 units on 36 × 40 pixels. Continue?"] and win._active_result["size"] == 9
