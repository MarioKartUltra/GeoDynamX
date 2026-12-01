# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Nothing is drawn on the Map or in the Vector view until it is sent there: a dataset, a tool's layer
and an ROI each enter the stack by "Send to Map" in the Processing tree and leave it by "Remove from
Map"; what was sent is kept with the project."""
from __future__ import annotations

from tests.test_roi_shell_flow import _save, plain_window, registered_builtins  # noqa: F401


def _rows(win) -> set:
    return set(win.project.layer_stack.row_ids())


def _labels(menu) -> list:
    return [a.text() for a in menu.actions()]


def test_an_opened_dataset_is_not_on_the_map_until_it_is_sent(plain_window):
    win = plain_window
    sid = win.layer.source_id
    assert _rows(win) == set() and not win._map_sent("source", sid)
    assert win._stack_entry_flags(win.layer) is None                    # nor in the Vector view
    assert "Send to Map" in _labels(win.layer_list._build_source_context_menu(sid))
    win.layer_list.sendToMapRequested.emit("source", sid, True)
    assert _rows(win) == {f"src:{sid}"} and win._map_sent("source", sid)
    assert win._stack_entry_flags(win.layer)["show_raster"] is True
    assert "Remove from Map" in _labels(win.layer_list._build_source_context_menu(sid))
    win.layer_list.sendToMapRequested.emit("source", sid, False)
    assert _rows(win) == set() and not win._map_sent("source", sid)


def test_a_tools_layer_enters_when_sent_and_stays_out_once_removed(plain_window, qtbot):
    win = plain_window
    dataset = win.layer
    win.add_device("holder_measure")
    qtbot.waitUntil(lambda: win._thread is None and win._holder_raster_ref is not None, timeout=60000)
    layer = win.layer
    assert layer is not dataset and _rows(win) == set()
    win.layer_list.sendToMapRequested.emit("layer", str(layer.layer_id), True)
    assert f"prod:{layer.layer_id}" in _rows(win) and f"src:{dataset.source_id}" not in _rows(win)
    assert layer.tags["map.sent"] == "1" and win._map_sent("layer", str(layer.layer_id))
    win._reconcile_stack()                                              # a later pass keeps it
    assert f"prod:{layer.layer_id}" in _rows(win)
    win.layers_panel.removeRequested.emit(f"prod:{layer.layer_id}")     # "Remove from Map" on its row
    assert _rows(win) == set() and "map.sent" not in layer.tags
    win._reconcile_stack()
    assert _rows(win) == set()


def test_an_roi_outline_is_sent_like_the_rest(plain_window):
    win = plain_window
    _save(win, row=4, col=5, h=16, w=20)
    roi = win.project.rois[-1]
    assert f"roi:{roi.roi_id}" not in _rows(win)
    assert "Send to Map" in _labels(win.layer_list._build_roi_context_menu(roi.roi_id))
    win.layer_list.sendToMapRequested.emit("roi", roi.roi_id, True)
    assert f"roi:{roi.roi_id}" in _rows(win)


def test_what_was_sent_is_kept_with_the_project(plain_window, qtbot, tmp_path):
    win = plain_window
    sid = win.layer.source_id
    win.add_device("holder_measure")
    qtbot.waitUntil(lambda: win._thread is None and win._holder_raster_ref is not None, timeout=60000)
    layer = win.layer
    win.layer_list.sendToMapRequested.emit("layer", str(layer.layer_id), True)
    payload = win.project.layer_stack.to_payload()
    from dynamix.model.layer_stack import LayerStack

    again = LayerStack.from_payload(payload)
    assert f"prod:{layer.layer_id}" in again.row_ids() and f"src:{sid}" not in again.row_ids()
    assert layer.tags["map.sent"] == "1"                                # the layer's tags travel with the project


def test_a_layer_with_rows_in_a_saved_stack_counts_as_sent(plain_window, qtbot):
    """A project saved while rows were given automatically: what it holds in its stack stays."""
    from dynamix.model.layer_stack import Row

    win = plain_window
    win.add_device("holder_measure")
    qtbot.waitUntil(lambda: win._thread is None and win._holder_raster_ref is not None, timeout=60000)
    layer = win.layer
    win.project.layer_stack.insert(Row(f"prod:{layer.layer_id}", "product"))
    win._reconcile_stack()
    assert layer.tags.get("map.sent") == "1" and f"prod:{layer.layer_id}" in _rows(win)


def test_a_band_rows_tool_is_sent_from_its_row_and_within_a_selection(qtbot, registered_builtins):
    import numpy as np

    from dynamix.core.frames import LocalFrame
    from dynamix.core.rasterfield import RasterField
    from dynamix.shell.main_window import MainWindow

    values = np.random.default_rng(4).standard_normal((40, 50, 3)).cumsum(0)
    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win.load_field(RasterField(name="stack", values=values, frame=LocalFrame(),
                               x_axis=np.arange(50.0), y_axis=np.arange(40.0)),
                   "/nonexistent/stack.npz")
    master = win.layer
    band = next(l for l in win.project.layers
                if l.parent_id == master.layer_id and l.tags.get("band.id"))
    panel = win.layer_list
    panel.select_layer(band.layer_id)
    win.add_device("cdf_edges")                            # a tool on a band row edits the band's layer
    qtbot.waitUntil(lambda: win._thread is None and not win.is_computing, timeout=60000)
    assert win.layer is band and _rows(win) == set()
    item = panel._layer_items[band.layer_id]
    assert "Send to Map" in _labels(panel._build_context_menu(item, band.layer_id))
    panel.sendToMapRequested.emit("layer", str(band.layer_id), True)
    ours = {r for r in _rows(win) if r.split(":")[1] == str(band.layer_id)}
    assert ours and band.tags["map.sent"] == "1"
    assert "Remove from Map" in _labels(panel._build_context_menu(item, band.layer_id))
    panel.sendToMapRequested.emit("layer", str(band.layer_id), False)
    assert _rows(win) == set()
    panel._send_selection([item, panel._source_headers[master.source_id]])   # a band row among others
    assert ours <= _rows(win) and f"src:{master.source_id}" in _rows(win)
