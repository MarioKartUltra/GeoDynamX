# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""A tool's raster on its own coarser grid that is data (the Recurrence map's one pixel per window) is
drawn where its samples sit and forks as a dataset at that pitch, its axes the field's at the samples."""
from __future__ import annotations

import numpy as np
import pytest

from dynamix.core.derivative import raster_choices, result_grid
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.model.param import Param, ParamKind
from tests.test_roi_shell_flow import _fork, registered_builtins  # noqa: F401

GRID = np.arange(36.0).reshape(6, 6)


class _Windows:
    """Windows of 24 px every 12 on a 96 px field, the first at (6, 6): a value per window, shown on
    the field's pixels or on the windows' own grid."""

    name = "stub_windows"
    params = (Param("grid", ParamKind.CHOICE, default="windows", choices=("field", "windows"), label="Output grid",
                    view=True),)

    def compute(self, field, params, *, progress=None):
        return {"extrema": [], "scales": np.array([1.0]), "_shape": np.shape(field.values)[:2]}

    def view(self, result, params):
        if params.get("grid", "windows") == "field":
            return {**result, "raster_out": np.kron(np.pad(GRID, 1, constant_values=np.nan), np.ones((12, 12)))}
        return {**result, "raster_out": GRID.astype(np.float32), "_display_stride": 12, "_full_dims": (96, 96),
                "_raster_display_offset": (17.5, 17.5), "_raster_is_data": True}

    def cache_key(self, source_id, params):
        from dynamix.engine.cache import cache_key
        from dynamix.model.device import keyed_params

        return cache_key(self.name, source_id, keyed_params(self, params))


def _field():
    x = np.arange(96.0)
    return RasterField(name="f", values=np.add.outer(x, x), frame=LocalFrame(), x_axis=10.0 + 2.0 * x, y_axis=x)


def test_the_fork_takes_the_coarse_raster_alone_on_its_own_axes():
    field = _field()
    shown = _Windows().view({"_shape": (96, 96)}, {"grid": "windows"})
    assert [(label, a.shape) for label, a in raster_choices(shown, shown_label="as shown")] == [("as shown", (6, 6))]
    _frame, x, y = result_grid(shown, field)
    np.testing.assert_allclose(y, 17.5 + 12.0 * np.arange(6))                       # the windows' centres, in rows
    np.testing.assert_allclose(x, 10.0 + 2.0 * (17.5 + 12.0 * np.arange(6)))        # and on the field's own x axis
    painted = _Windows().view({"_shape": (96, 96)}, {"grid": "field"})
    assert [a.shape for _label, a in raster_choices(painted)] == [(96, 96)]
    np.testing.assert_array_equal(result_grid(painted, field)[1], field.x_axis)


def test_the_coarse_raster_is_drawn_at_its_windows_and_forks_as_a_dataset(qtbot, registered_builtins, monkeypatch):
    from dynamix.model.device import register_device
    from dynamix.shell.main_window import MainWindow

    def rect():
        r = win.canvas.image_item.mapRectToView(win.canvas.image_item.boundingRect())
        return (r.x(), r.y(), r.width(), r.height())

    register_device(_Windows())
    win = MainWindow(steps=(("stub_windows", {}),))
    qtbot.addWidget(win)
    with qtbot.waitSignal(win.resolved, timeout=10000):
        win.load_field(_field(), "/nonexistent/windows.npz")
    qtbot.waitUntil(lambda: win._holder_raster_ref is not None, timeout=10000)
    assert rect() == (11.5, 11.5, 72.0, 72.0)            # six blocks of 12 px, the first about pixel 17.5
    forked = _fork(win, monkeypatch, win.layer.layer_id)
    data = win._field_for_source(forked.source_id)
    np.testing.assert_array_equal(np.asarray(data.values), GRID)
    np.testing.assert_allclose(data.y_axis, 17.5 + 12.0 * np.arange(6))
    np.testing.assert_allclose(data.x_axis, 10.0 + 2.0 * (17.5 + 12.0 * np.arange(6)))
    assert win._display_pitch(data) == pytest.approx((12.0, 12.0))                  # a dataset at the windows' pitch
