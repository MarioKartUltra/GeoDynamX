# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Spectra window (spec 48 §3.3–3.4): the registry's rows listed, the shown ones drawn in
their symbology with their point classes, bars and one tangent, the default panels D(h) and τ(q)
with the others from the Panels menu, the measure relabelling, and the list's actions."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6 import QtCore, QtWidgets

from dynamix.model.spectra import Spectrum, tangent_at
from dynamix.shell.spectra_board import SpectraBoardModel
from dynamix.shell.spectra_window import (
    DEFAULT_PANELS,
    SpectraRowsModel,
    SpectraWindow,
    SymbologyDialog,
)


class _Host(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.spectra_board = SpectraBoardModel(self)
        self.status: list = []
        self.spectra_board.sent.connect(self.status.append)


@pytest.fixture
def host(qtbot):
    widget = _Host()
    qtbot.addWidget(widget)
    return widget


def _curves(p=0.3, n=31):
    q = np.linspace(-3.0, 5.0, n)
    pq, rq = p ** q, (1 - p) ** q
    tau = -np.log2(pq + rq)
    w = pq / (pq + rq)
    alpha = -(w * np.log2(p) + (1 - w) * np.log2(1 - p))
    f = -(w * np.log2(w) + (1 - w) * np.log2(1 - w))
    return q, tau, alpha, f


def _identity(layer="L1", window=(1.0, 5.0), tool="k1", **settings):
    return {"tool": {"recipe": tool, "layer_id": layer, "layer": "A"}, "scale_window": window,
            "fit_mode": "naive", "table": "std", "settings": {"eta": 0.0, **settings}}


def _canonical(**kw):
    q, tau, alpha, f = _curves()
    return Spectrum(name="canonical · A", full_name="canonical (Arneodo WTMM) · A", kind="canonical",
                    h=alpha, D=f, dD=np.full(q.size, 0.03), err_kind="se_fit",
                    curves={"tau": (q, tau), "h": (q, alpha), "D": (q, f)}, identity=_identity(),
                    producer={"window": "construction", "tool": "k1"}, **kw)


def _generalized(**kw):
    h = np.linspace(0.1, 0.9, 9)
    classes = ["upper_bound"] + ["estimate"] * 6 + ["unconverged", "upper_bound"]
    return Spectrum(name="generalized", full_name="generalized spectrum · A", kind="generalized",
                    h=h, D=1.0 - 3.0 * (h - 0.5) ** 2, point_class=classes, identity=_identity(tool="g1"),
                    producer={"window": "generalized", "tool": "g1"}, **kw)


def _window(qtbot, host):
    window = SpectraWindow(host.spectra_board, parent=host)
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)
    return window


def _items(window, panel, cls):
    plot = window.plots[panel]
    return [it for p, it in window._items if p is plot and isinstance(it, cls)]


def test_live_rows_are_listed_but_drawn_only_when_ticked_or_pinned(qtbot, host):
    board = host.spectra_board
    live = board.publish(_canonical())
    window = _window(qtbot, host)
    assert window.model.rowCount() == 1
    assert window.model.data(window.model.index(0, SpectraRowsModel.STATE)) == "live"
    assert _items(window, "D(h)", pg.ScatterPlotItem) == [] and window.drawn_spectra() == []
    board.set_visible(live, True)
    assert len(_items(window, "D(h)", pg.ScatterPlotItem)) == 1 and len(window.drawn_spectra()) == 1
    board.set_visible(live, False)
    pinned = board.pin(live)
    assert window.model.rowCount() == 2 and board.get(pinned).visible
    assert window.model.data(window.model.index(1, SpectraRowsModel.STATE)) == "pinned"
    assert [r["state"] for r in window.drawn_spectra()] == ["pinned"]
    assert host.status[-1].startswith("pinned on Spectra")


def test_point_classes_draw_open_and_the_legend_names_them_once(qtbot, host):
    board = host.spectra_board
    g = board.add(_generalized())
    window = _window(qtbot, host)
    scatters = _items(window, "D(h)", pg.ScatterPlotItem)
    filled = [s for s in scatters if s.opts["brush"] is not None and s.opts["brush"] != pg.mkBrush(None)
              and s.opts["size"] > 2.5]
    rings = [s for s in scatters if s.opts["brush"] is None or s.opts["brush"] == pg.mkBrush(None)]
    assert len(filled) == 1 and len(rings) == 1
    assert len(filled[0].data) == 6 and len(rings[0].data) == 3
    cores = [s for s in scatters if s.opts["size"] <= 2.5]
    assert len(cores) == 1 and len(cores[0].data) == 1
    names = [label.text for _sample, label in window.legend.items]
    assert names[0] == "generalized" and any("upper bound" in n for n in names)
    assert len(_items(window, "D(h)", pg.ErrorBarItem)) == 0      # no bars on a row without them
    assert board.get(g).has_bounds


def test_default_panels_and_the_panels_menu(qtbot, host):
    board = host.spectra_board
    board.add(_canonical())
    window = _window(qtbot, host)
    assert DEFAULT_PANELS == ("D(h)", "tau") and window.shown_panels() == ("D(h)", "tau")
    assert window.plots["D(h)"].isVisible() and window.plots["tau"].isVisible()
    assert not window.plots["h"].isVisible() and not window.plots["c"].isVisible()
    assert len(_items(window, "tau", pg.PlotDataItem)) == 1 and _items(window, "h", pg.PlotDataItem) == []
    window.panel_actions["h"].setChecked(True)
    window._refresh()
    assert window.plots["h"].isVisible() and len(_items(window, "h", pg.PlotDataItem)) == 1
    assert window.shown_panels() == ("D(h)", "tau", "h")


def test_a_measure_row_relabels_the_panels_and_fills_the_renyi_panel(qtbot, host):
    board = host.spectra_board
    k = board.add(_canonical())
    window = _window(qtbot, host)
    assert window.plots["D(h)"].getAxis("left").labelText == "D(h)"
    board.set_type(k, "measure")
    assert window.plots["D(h)"].getAxis("left").labelText == "f(α)"
    assert window.plots["D(h)"].getAxis("bottom").labelText == "α"
    assert window.plots["h"].getAxis("left").labelText == "α(q)"
    window.panel_actions["Dq"].setChecked(True)
    window._refresh()
    items = _items(window, "Dq", pg.PlotDataItem)
    assert len(items) == 1
    q, dq = items[0].getData()
    one = np.isclose(q, 1.0)
    assert one.sum() == 1 and np.isfinite(dq[one]).all()
    board.add(_generalized())
    assert window.plots["D(h)"].getAxis("left").labelText == "D(h) · f(α)"


def test_one_tangent_per_row_from_the_list(qtbot, host):
    board = host.spectra_board
    k = board.add(_canonical())
    window = _window(qtbot, host)
    assert window._tangents == []
    window.set_tangent_at(k, 1.0)
    assert len(window._tangents) == 1 and board.get(k).tangent["q_c"] == 1.0
    assert abs(board.get(k).tangent["intercept"]) < 1e-9             # τ(1) = 0: through the origin
    window.set_tangent_at(k, 2.0)
    assert len(window._tangents) == 1 and board.get(k).tangent["q_c"] == 2.0
    assert board.get(k).record()["tangent_origin"] == "chosen"
    line, tangent = window._tangents[0]
    x, y = line.getData()
    np.testing.assert_allclose(y, tangent["intercept"] + 2.0 * x)
    board.set_tangent(k, None)
    assert window._tangents == [] and board.get(k).tangent is None
    g = board.add(_generalized())
    window.set_tangent_at(g, 1.0)
    assert board.get(g).tangent_origin == "supporting"
    menu = window.row_menu(k)
    texts = [a.text() for a in menu.actions()]
    assert texts[:2] == ["Rename…", "Spectrum type"] and "Tangent" in texts and "Symbology…" in texts
    assert tangent_at(board.get(k), 1.0)["origin"] == "chosen"


def test_renaming_and_removing_from_the_list_reach_the_board_and_the_legend(qtbot, host):
    board = host.spectra_board
    k = board.add(_canonical())
    live = board.publish(_generalized())
    window = _window(qtbot, host)
    model = window.model
    assert model.setData(model.index(0, SpectraRowsModel.NAME), "mine", QtCore.Qt.ItemDataRole.EditRole)
    assert board.get(k).name == "mine" and [label.text for _s, label in window.legend.items] == ["mine"]
    assert model.setData(model.index(0, SpectraRowsModel.BARS), QtCore.Qt.CheckState.Unchecked,
                         QtCore.Qt.ItemDataRole.CheckStateRole)
    assert board.get(k).show_errors is False and _items(window, "D(h)", pg.ErrorBarItem) == []
    window.remove_key(live)                                        # a live row goes too
    assert model.rowCount() == 1 and [e.key for e in board.entries()] == [k]
    live = board.publish(_generalized())                           # its producer publishes afresh
    assert [e.key for e in board.entries()] == [k, live]
    window.remove_key(k)                                           # a pinned row goes
    assert model.rowCount() == 1 and [e.key for e in board.entries()] == [live]
    window.select_keys([live])
    assert window.selected_keys() == [live]
    window._show_detail()
    assert "generalized" in window.detail.toPlainText() and "upper_bound" in window.detail.toPlainText()


def test_the_symbology_dialog_writes_every_knob(qtbot, host):
    board = host.spectra_board
    k = board.add(_canonical())
    window = _window(qtbot, host)
    dialog = SymbologyDialog(board, k, window)
    qtbot.addWidget(dialog)
    dialog.marker.setCurrentIndex(1)                                # square
    dialog.marker_size.setValue(7.0)
    dialog.line.setCurrentIndex(2)                                  # dashed
    dialog.line_width.setValue(2.5)
    dialog.bars.setChecked(False)
    dialog.accept()
    row = board.get(k)
    assert (row.symbology.marker, row.symbology.marker_size, row.symbology.line, row.symbology.line_width) == (
        "s", 7.0, "dashed", 2.5)
    assert row.show_errors is False
    lines = [it for it in _items(window, "D(h)", pg.PlotDataItem) if it.opts["pen"] is not None]
    assert lines and lines[0].opts["pen"].style() == QtCore.Qt.PenStyle.DashLine
    dots = [s for s in _items(window, "D(h)", pg.ScatterPlotItem) if s.opts["size"] == 7.0]
    assert dots and dots[0].opts["symbol"] == "s"


def test_the_window_detaches_when_hidden_and_catches_up_when_shown(qtbot, host):
    board = host.spectra_board
    window = _window(qtbot, host)
    assert window._connected
    window.hide()
    assert not window._connected
    board.add(_canonical())
    assert window.model.rowCount() == 0
    window.show()
    qtbot.waitExposed(window)
    assert window._connected and window.model.rowCount() == 1 and len(window.drawn_spectra()) == 1


def test_an_export_chooses_panels_and_rows_and_puts_them_back(qtbot, host):
    board = host.spectra_board
    a = board.add(_canonical())
    b = board.add(_generalized())
    window = _window(qtbot, host)
    panels, rows = window.export_choices()
    assert [(k, on) for k, _l, on in panels] == [("D(h)", True), ("tau", True), ("h", False), ("c", False), ("Dq", False)]
    assert [(k, on) for k, _n, on in rows] == [(a, True), (b, True)]
    with window.export_selection(["D(h)"], [b]):
        assert window.shown_panels() == ("D(h)",) and not window.plots["tau"].isVisible()
        record = window.figure_record()
        assert record["panels"] == ["D(h)"] and [r["name"] for r in record["spectra"]] == ["generalized"]
    assert window.shown_panels() == ("D(h)", "tau") and [r["name"] for r in window.drawn_spectra()] == [
        "canonical · A", "generalized"]


def test_rows_draw_top_first_and_move_by_drop(qtbot, host):
    board = host.spectra_board
    a = board.add(_canonical())
    b = board.add(_generalized())
    window = _window(qtbot, host)
    z_of = {}
    for plot, item in window._items:
        if plot is window.plots["D(h)"] and isinstance(item, pg.ScatterPlotItem):
            z_of.setdefault(round(item.zValue()), item)
    assert sorted(z_of) == [1, 2]                                   # the top row (a) in front of the second
    window.move_rows([b], 0)
    assert [e.key for e in board.entries()] == [b, a]
    assert window.model.key_at(0) == b
    window.select_keys([a])
    window._drop_selected_at(0)
    assert [e.key for e in board.entries()] == [a, b]


def test_the_tangent_label_is_the_intercept_s_number_and_can_be_moved_or_hidden(qtbot, host):
    from dynamix.model.spectra import Symbology

    board = host.spectra_board
    k = board.add(_canonical())
    window = _window(qtbot, host)
    window.set_tangent_at(k, 2.0)
    t = board.get(k).tangent
    labels = [it for p, it in window._items if p is window.plots["D(h)"] and isinstance(it, pg.TextItem)]
    assert len(labels) == 1 and labels[0].toPlainText() == f"{t['intercept']:.3g}"
    assert (labels[0].pos().x(), labels[0].pos().y()) == (0.0, t["intercept"])     # at h = 0
    window._on_label_moved(k, 0.5, 1.25)                              # dragged: kept on the row
    assert board.get(k).symbology.tangent_label_pos == [0.5, 1.25]
    labels = [it for p, it in window._items if p is window.plots["D(h)"] and isinstance(it, pg.TextItem)]
    assert (labels[0].pos().x(), labels[0].pos().y()) == (0.5, 1.25)
    board.set_symbology(k, Symbology(tangent_label="full", tangent_line="dotted", tangent_width=2.5))
    labels = [it for p, it in window._items if p is window.plots["D(h)"] and isinstance(it, pg.TextItem)]
    assert labels[0].toPlainText().startswith("q = 2:") and (labels[0].pos().x(), labels[0].pos().y()) == (0.0, t["intercept"])
    line = window._tangents[0][0]
    assert line.opts["pen"].style() == QtCore.Qt.PenStyle.DotLine and line.opts["pen"].widthF() == 2.5
    board.set_symbology(k, Symbology(tangent_label="off"))
    assert not [it for p, it in window._items if p is window.plots["D(h)"] and isinstance(it, pg.TextItem)]
    assert len(window._tangents) == 1                                 # the line stays, the label goes
    assert board.get(k).record()["symbology"]["tangent_label"] == "off"


def test_reference_lines_paper_background_and_the_floating_list(qtbot, host):
    from dynamix.shell.theme import current

    board = host.spectra_board
    board.add(_canonical())
    window = _window(qtbot, host)
    lines = [(line.angle, float(line.value())) for line, _d in window._reference_lines
             if line.scene() is window.plots["D(h)"].scene()]
    assert sorted(lines) == [(0, 0.0), (0, 2.0), (90, 0.0)]            # D = 0, D = 2 and h = 0
    assert not window.paper
    window.paper_check.setChecked(True)
    assert window.paper and window.plots["D(h)"].backgroundBrush().color().name() == current().ink
    assert window.plots["D(h)"].getAxis("left").textPen().color().name() == current().ground
    window.paper_check.setChecked(False)
    assert window.plots["D(h)"].backgroundBrush().color().name() == current().ground
    assert window.splitter.widget(0) is window.left and not window.left.isWindow()
    window.set_list_floating(True)
    assert window.left.isWindow() and window.float_check.isChecked() and window.left.isVisible()
    assert window.model.rowCount() == 1                               # the list still works afloat
    window.set_list_floating(False)
    assert not window.left.isWindow() and window.splitter.widget(0) is window.left


def test_a_curve_with_no_finite_value_draws_nothing_and_raises_no_warning(qtbot, host):
    """A row's curve of q with no finite value adds no item to its panel: a symbol item over
    all-NaN values warns at every range query and draws nothing anyway."""
    import warnings

    q, tau, alpha, f = _curves()
    s = Spectrum(name="cumulant · A", full_name="cumulant · A", kind="cumulant", h=alpha, D=f,
                 curves={"tau": (q, tau), "c": (q, np.full(q.size, np.nan))}, identity=_identity(),
                 producer={"window": "cumulants", "tool": "k1"})
    host.spectra_board.add(s)
    window = _window(qtbot, host)
    window.panel_actions["c"].setChecked(True)
    window._refresh()
    assert _items(window, "c", pg.PlotDataItem) == [] and len(_items(window, "tau", pg.PlotDataItem)) == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for panel in ("c", "tau", "D(h)"):
            window.plots[panel].getViewBox().updateAutoRange()
    assert not [w for w in caught if "All-NaN" in str(w.message)]
