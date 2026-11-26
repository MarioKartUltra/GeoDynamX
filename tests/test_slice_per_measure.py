# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""A colour slice belongs to the measure it was drawn on: a tool whose view-only choice picks which
of its rasters is on the canvas keeps one slice per choice, and an open Slice window follows the
choice."""
from __future__ import annotations

import numpy as np
import pytest

from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.model.param import Param, ParamKind
from tests.test_shell_window import (_closed_after_its_compute, _log_computes,  # noqa: F401
                                     stub_devices)

_FIELD = RasterField(name="two", values=np.linspace(0.0, 1.0, 16 * 16).reshape(16, 16), frame=LocalFrame(),
                     x_axis=np.arange(16.0), y_axis=np.arange(16.0))


class _TwoMeasures:
    """A transform with two rasters; its view-only Show picks the one on the canvas."""

    name = "stub_two_measures"
    params = (Param("show", ParamKind.CHOICE, default="low", choices=("low", "high"), label="Show", view=True),
              Param("other", ParamKind.CHOICE, default="x", choices=("x", "y"), label="Other"))

    def compute(self, field, params, *, progress=None):
        values = np.asarray(getattr(field, "values", field), dtype=np.float64)
        return {"low": values, "high": 100.0 + 50.0 * values, "extrema": [], "scales": np.array([1.0])}

    def view(self, result, params):
        show = params.get("show", "low")
        return {**result, "raster_out": result[show], "params": {**result.get("params", {}), "show": show}}

    def cache_key(self, source_id, params):
        from dynamix.engine.cache import cache_key
        from dynamix.model.device import keyed_params

        return cache_key(self.name, source_id, keyed_params(self, params))


@pytest.fixture
def shown(qtbot, stub_devices):
    from dynamix.model.device import register_device
    from dynamix.shell.main_window import MainWindow

    register_device(_TwoMeasures())
    win = MainWindow(steps=(("stub_two_measures", {}),))
    _closed_after_its_compute(qtbot, win)
    _log_computes(win)
    with qtbot.waitSignal(win.resolved, timeout=10000):
        win.load_field(_FIELD, "mem:two")
    return win


def _on_canvas(win) -> np.ndarray:
    return np.asarray(win._holder_raster_ref[1])


def test_each_measure_keeps_its_own_slice(shown):
    win = shown
    assert _on_canvas(win).max() <= 1.0
    win._on_levels_applied("0.25,0.5", "", 0)
    win._on_param_changed(0, "show", "high")
    assert _on_canvas(win).min() >= 100.0
    assert "ui.levels" not in win.layer.tags and not win.canvas._levels      # a measure never sliced draws unsliced
    win._on_levels_applied("120", "#000000,#ffffff", 3)
    win._on_param_changed(0, "show", "low")
    assert win.layer.tags["ui.levels"] == "0.25,0.5" and not win.layer.tags.get("ui.levels_colors")
    assert win.canvas._levels
    win._on_param_changed(0, "show", "high")
    assert (win.layer.tags["ui.levels"], win.layer.tags["ui.levels_colors"], win.layer.tags["ui.levels_sieve"]) == \
        ("120", "#000000,#ffffff", "3")


def test_a_knob_that_is_no_view_choice_leaves_the_slice(shown):
    win = shown
    win._on_levels_applied("0.25,0.5", "", 0)
    win._on_param_changed(0, "other", "y")
    assert win.layer.tags["ui.levels"] == "0.25,0.5"


def test_an_open_slice_window_follows_the_measure(shown):
    from dynamix.shell.levels_dialog import LevelsDialog

    win = shown
    win._on_levels_dialog_requested()
    first = win.findChildren(LevelsDialog)[-1]
    assert float(np.nanmax(first._finite)) <= 1.0
    win._on_param_changed(0, "show", "high")
    open_now = [d for d in win.findChildren(LevelsDialog) if d.isVisible()]
    assert len(open_now) == 1 and open_now[0] is not first
    assert float(np.nanmin(open_now[0]._finite)) >= 100.0


def test_a_layer_without_a_slice_stores_nothing(shown):
    win = shown
    win._on_param_changed(0, "show", "high")
    win._on_param_changed(0, "show", "low")
    assert not any(k.startswith("ui.levels") for k in win.layer.tags)
