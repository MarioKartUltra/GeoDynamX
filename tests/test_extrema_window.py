# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Extrema window: one control for how a layer's maxima are drawn on every view. Each row
proposes one of the layer's display tags through the signal the Display section uses; showing a
style proposes nothing."""
import numpy as np
import pytest

STYLE = {"extrema_colour": "single", "extrema_by": "modulus", "extrema_ramp": "viridis",
         "extrema_range": None, "color_extrema": "#c8c8c8", "color_hchain_neg": "#4682dc",
         "color_hchain": "#ffffff", "color_vtrail": "#ff8800", "color_arrows": "#ffb000",
         "arrows": "off", "show_isolated": False, "show_trails": False, "point_size": 3.0,
         "line_width": 1.0}


@pytest.fixture
def win(qtbot):
    from dynamix.shell.extrema_window import ExtremaWindow

    w = ExtremaWindow()
    qtbot.addWidget(w)
    w.sent = []
    w.styleChanged.connect(lambda name, value: w.sent.append((name, value)))
    return w


def test_showing_a_style_proposes_nothing_and_the_ramp_rows_show_under_ramp_alone(win):
    win.set_style(STYLE)
    assert win.sent == []
    assert win.colour_combo.currentData() == "single" and win.ramp_rows.isHidden()
    win.set_style({**STYLE, "extrema_colour": "ramp", "extrema_by": "h", "extrema_ramp": "magma",
                   "arrows": "wtmmm", "show_isolated": True, "show_trails": True, "point_size": 5.0})
    assert win.sent == []
    assert not win.ramp_rows.isHidden()
    assert (win.by_combo.currentData(), win.ramp_combo.currentText()) == ("h", "magma")
    assert win.arrows_combo.currentData() == "wtmmm"
    assert win.isolated_check.isChecked() and win.lines_check.isChecked()
    assert win.point_size_spin.value() == 5.0


def test_each_row_proposes_its_tag(win, monkeypatch):
    win.set_style(STYLE)
    win.colour_combo.setCurrentIndex(win.colour_combo.findData("ramp"))
    win.by_combo.setCurrentIndex(win.by_combo.findData("h"))
    win.ramp_combo.setCurrentText("magma")
    win.arrows_combo.setCurrentIndex(win.arrows_combo.findData("all"))
    win.isolated_check.setChecked(True)
    win.lines_check.setChecked(True)
    win.point_size_spin.setValue(4.5)
    win.line_width_spin.setValue(2.0)
    assert win.sent == [("extrema_colour", "ramp"), ("extrema_by", "h"), ("extrema_ramp", "magma"),
                        ("arrows", "all"), ("show_isolated", True), ("show_trails", True),
                        ("point_size", 4.5), ("line_width", 2.0)]
    win.sent.clear()
    monkeypatch.setattr(win, "_pick_color", lambda initial: "#102030")
    for key in ("color_extrema", "color_hchain_neg", "color_hchain", "color_arrows", "color_vtrail"):
        win.swatches[key].click()
    assert win.sent == [(k, "#102030") for k in ("color_extrema", "color_hchain_neg", "color_hchain",
                                                  "color_arrows", "color_vtrail")]
    win.sent.clear()
    monkeypatch.setattr(win, "_pick_color", lambda initial: None)        # the picker cancelled
    win.swatches["color_extrema"].click()
    assert win.sent == []


def test_the_histogram_shows_the_numbers_and_its_handles_set_the_range(win, qtbot):
    win.set_style({**STYLE, "extrema_colour": "ramp"})
    values = np.r_[np.linspace(-2.0, 6.0, 401), np.nan]
    win.set_scalars(values)
    lo, hi = win.range_region.getRegion()
    assert (lo, hi) == pytest.approx(np.percentile(values[:-1], [2.0, 98.0]))     # no range set: the percentiles
    assert win.sent == []
    edges, counts = win._hist_item.getData()
    assert counts.sum() == 401 and edges[0] <= -2.0 and edges[-1] >= 6.0
    win.range_region.setRegion((0.0, 3.0))
    win.range_region.sigRegionChangeFinished.emit(win.range_region)
    assert win.sent[-1] == ("extrema_range", "0,3")
    win.set_style({**STYLE, "extrema_colour": "ramp", "extrema_range": (0.0, 3.0)})
    assert win.range_region.getRegion() == pytest.approx((0.0, 3.0))
    win.sent.clear()
    win.auto_button.click()
    assert win.sent == [("extrema_range", "")]


def test_maxima_without_a_number_say_so(win):
    win.set_style({**STYLE, "extrema_colour": "ramp", "extrema_by": "sign"})
    win.set_scalars(np.full(12, np.nan))
    assert not win.empty_label.isHidden() and "no number" in win.empty_label.text()
    win.set_scalars(np.arange(12.0))
    assert win.empty_label.isHidden()


@pytest.fixture
def window(qtbot, clean_registry):
    from dynamix.shell.main_window import MainWindow

    w = MainWindow()
    qtbot.addWidget(w)
    return w


def _load(qtbot, window, name, seed):
    from dynamix.core.frames import LocalFrame
    from dynamix.core.rasterfield import RasterField

    values = np.random.default_rng(seed).normal(size=(16, 16))
    field = RasterField(name=name, values=values, frame=LocalFrame(units="px"),
                        x_axis=np.arange(16.0), y_axis=np.arange(16.0))
    with qtbot.waitSignal(window.resolved, timeout=10000):
        window.load_field(field, f"mem:{name}")
    return window.layer


def test_the_display_sections_button_opens_one_window_that_follows_the_active_layer(qtbot, window):
    first = _load(qtbot, window, "a", 0)
    window.right_panel.extrema_button.click()
    win = window._extrema_window
    assert win is not None and win.isVisible() and win.colour_combo.currentData() == "single"
    win.colour_combo.setCurrentIndex(win.colour_combo.findData("ramp"))
    assert first.tags["ui.extrema_colour"] == "ramp"
    assert window.canvas._extrema_ramp == ("modulus", "viridis", None)
    win.isolated_check.setChecked(True)
    assert first.tags["ui.show_isolated"] == "True" and window.right_panel.isolated_check.isChecked()
    window.right_panel.arrows_combo.setCurrentIndex(window.right_panel.arrows_combo.findData("wtmmm"))
    assert win.arrows_combo.currentData() == "wtmmm"                # the Display section's own rows reach it
    second = _load(qtbot, window, "b", 1)
    assert window.layer is second and win.colour_combo.currentData() == "single"
    assert not win.isolated_check.isChecked()
    window.right_panel.extrema_button.click()
    assert window._extrema_window is win                            # one window
