# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The raster a field stage draws while its knobs move: Binarize's labels on the canvas at the
edit, ahead of the run of the tool behind it."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import make_field
from dynamix.devices.binarize import Binarize
from dynamix.model.device import defaults_for

QUICK = {"three_point": "off", "clusters": False, "chords": False, "r_max": 16}


def _labels(values, divide):
    return (np.asarray(values) >= divide).astype(np.float64)


def test_binarizes_sketch_is_the_labels_of_a_run():
    field = make_field(shape=(40, 50))
    stage = Binarize()
    assert not hasattr(stage, "preview")        # that name is the engine's progressive preview of a leading tool
    for params in ({"divide_from": "slider", "divide": 3.0}, {"divide_from": "histogram"},
                   {"phases": 3}, {"divide_from": "slider", "divide": 3.0, "high_is_one": False}):
        params = {**defaults_for(stage), **params}
        ran = stage.compute(field, params).values
        np.testing.assert_array_equal(stage.sketch(field, params), ran)
        np.testing.assert_array_equal(stage.sketch(field, params, stride=7), ran[::7, ::7])


@pytest.fixture
def window(qtbot, clean_registry):
    """A main window on a 40 × 50 field, auto-run on, with ``chain(*steps)`` to build a chain and
    wait for it and ``settle()`` to wait for a run."""
    from dynamix.devices import register_builtin_devices
    from dynamix.model.device import get_device
    from dynamix.shell.main_window import MainWindow

    register_builtin_devices()
    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win._auto_run_action.setChecked(True)
    win.show()
    win.load_field(make_field(shape=(40, 50)), "mem:x")

    def settle():
        qtbot.waitUntil(lambda: win._thread is None and win.layer.layer_id not in win._pending_layers, timeout=60000)

    def chain(*steps):
        desc = [{"device": name, "params": {**defaults_for(get_device(name)), **params}} for name, params in steps]
        with qtbot.waitSignal(win.resolved, timeout=60000):
            win.strips.set_steps(desc, field=win.field)
            win._on_chain_edited(desc)
            qtbot.wait(30)                            # a primary tool's layer spawns one tick later
        settle()

    win.chain, win.settle = chain, settle
    return win


def test_a_knob_of_binarize_draws_its_labels_before_the_run_lands(window):
    win = window
    values = np.asarray(win.field.values)
    low, high = (float(np.quantile(values, q)) for q in (0.5, 0.8))
    win.chain(("binarize", {"divide_from": "slider", "divide": low}), ("npoint_statistics", QUICK))
    assert win._names == ["binarize", "npoint_statistics"]
    np.testing.assert_array_equal(win.canvas._field.values, _labels(values, low))     # the run's own raster
    win._on_param_changed(0, "divide", high)
    assert win.is_computing                                                          # the statistics still run
    np.testing.assert_array_equal(win.canvas._field.values, _labels(values, high))
    win.settle()
    np.testing.assert_array_equal(win.canvas._field.values, _labels(values, high))
    assert win._active_result["phi"][1] == pytest.approx(_labels(values, high).mean())


def test_the_preview_is_decimated_and_the_landing_draws_the_whole_raster(window, monkeypatch):
    import dynamix.shell.main_window as mw
    from dynamix.roi.picture import display_stride

    win = window
    values = np.asarray(win.field.values)
    low, high = (float(np.quantile(values, q)) for q in (0.5, 0.8))
    win.chain(("binarize", {"divide_from": "slider", "divide": low}), ("npoint_statistics", QUICK))
    monkeypatch.setattr(mw, "_STAGE_PREVIEW_MAX_DIM", 8)
    win._on_param_changed(0, "divide", high)
    shown = win.canvas._field
    np.testing.assert_array_equal(shown.values, _labels(values, high)[::7, ::7])
    assert display_stride(shown) == 7
    rect = win.canvas.image_item.mapRectToView(win.canvas.image_item.boundingRect())
    assert (rect.x(), rect.y()) == (-3.5, -3.5) and abs(rect.width() - 50) < 7 and abs(rect.height() - 40) < 7
    win.settle()
    np.testing.assert_array_equal(win.canvas._field.values, _labels(values, high))


def test_under_manual_run_the_preview_stays_until_the_run(window):
    win = window
    values = np.asarray(win.field.values)
    low, high = (float(np.quantile(values, q)) for q in (0.5, 0.8))
    win.chain(("binarize", {"divide_from": "slider", "divide": low}), ("npoint_statistics", QUICK))
    win._auto_run_action.setChecked(False)
    win._on_param_changed(0, "divide", high)
    assert not win.is_computing and win.layer.layer_id in win._pending_layers
    np.testing.assert_array_equal(win.canvas._field.values, _labels(values, high))
    assert win._active_result["phi"][1] == pytest.approx(_labels(values, low).mean())   # the statistics wait


def test_on_a_region_the_preview_sits_on_the_region(window):
    win = window
    win._on_roi_save({"roi_row": 4, "roi_col": 5, "roi_h": 16, "roi_w": 20, "boundary": "auto"})
    region = np.asarray(win.field.values)[4:20, 5:25]
    low, high = (float(np.quantile(region, q)) for q in (0.5, 0.8))
    win.chain(("binarize", {"divide_from": "slider", "divide": low}), ("npoint_statistics", QUICK))
    assert win.layer.tags.get("roi.window") == "4,5,16,20"
    win._on_param_changed(0, "divide", high)
    shown = win.canvas._field
    np.testing.assert_array_equal(shown.values, _labels(region, high))
    assert shown.provenance["window"] == {"row_off": 4, "col_off": 5}
    rect = win.canvas.image_item.mapRectToView(win.canvas.image_item.boundingRect())
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == (4.5, 3.5, 20.0, 16.0)
    win.settle()
    np.testing.assert_array_equal(win.canvas._field.values, _labels(region, high))
