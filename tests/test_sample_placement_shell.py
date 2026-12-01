# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Placing datasets in a sample from the window: the dataset menu's "Place in sample…" and
"Remove placement", the header route and its refusals, the dialog's anchor nearest in time, the
Map drawing the sample together, a fork and a region of a placed dataset following it, a saved
project reopening placed, and the bar and the view extent carried through the placement.
Headers are written here with only the keys the header route reads."""
from __future__ import annotations

import numpy as np
import pytest
from test_roi_shell_flow import _fork, _Fork, _roi_child, _save, registered_builtins  # noqa: F401

from dynamix.core import sample_frame as sf
from dynamix.core.sample_frame import Placement

pytestmark = pytest.mark.usefixtures("everything_sent_to_map")

ROWS, COLS, STRIP = 72, 64, 8
#: Pixel size (µm), the stage's move from the zone image (µm) and the time of each image.
IMAGES = {"zone": (0.79057, (0.0, 0.0), "14:17:59"),
          "zoom": (0.15083, (-10.0, -8.0), "14:28:26"),
          "zoom2": (0.14639, (-6.0, -12.0), "14:36:03")}


def _header(name, date="2021-11-30"):
    px, move, time = IMAGES[name]
    keys = {"MAIN": {"Date": date, "Device": "SEM-1", "ImageStripSize": str(STRIP),
                     "PixelSizeX": f"{px}e-6", "PixelSizeY": f"{px}e-6", "Time": time},
            "SEM": {"ImageShiftX": "0.0", "ImageShiftY": "0.0", "ScanRotation": "0.0",
                    "StageRotation": "0.0", "StageTilt": "0.0",
                    "StageX": repr(-2.5e-3 + move[0] * 1e-6),
                    "StageY": repr(-0.75e-3 + move[1] * 1e-6)}}
    return "".join(f"[{s}]\n" + "".join(f"{k}={v}\n" for k, v in kv.items()) + "\n"
                   for s, kv in keys.items())


def _write(folder, name, stem=None, **header):
    import rasterio

    stem = stem or name
    tif = folder / f"{stem}.tif"
    offset = sum(map(ord, stem))                           # each file its own bytes and hash
    values = ((np.arange(ROWS * COLS) + offset) % 251).reshape(ROWS, COLS).astype("uint8")
    with rasterio.open(tif, "w", driver="GTiff", height=ROWS, width=COLS, count=1,
                       dtype="uint8") as dst:
        dst.write(values, 1)
    (folder / f"{stem}-tif.hdr").write_text(_header(name, **header), encoding="utf-8")
    return tif


@pytest.fixture
def cl_window(qtbot, registered_builtins, tmp_path):
    """A window holding the zone image and a closer view of one session, each read with its
    header: ``(window, {name: source_id}, folder)``."""
    from dynamix.shell.main_window import MainWindow

    win = MainWindow(steps=())
    qtbot.addWidget(win)
    ids = {}
    for name in ("zone", "zoom"):
        win.open_path(str(_write(tmp_path, name)))
        ids[name] = win.layer.source_id
    return win, ids, tmp_path


def _field(win, sid):
    return win._field_for_source(sid)


def _edges(field, matrix):
    """The map rectangle of a field's outer pixel edges through ``matrix``: (left, right, top,
    bottom), the box of the four corners."""
    x, y = np.asarray(field.x_axis), np.asarray(field.y_axis)
    dx, dy = x[1] - x[0], y[1] - y[0]
    xs = [x[0] - dx / 2, x[-1] + dx / 2]
    ys = [y[0] - dy / 2, y[-1] + dy / 2]
    cx, cy = sf.apply(matrix, np.array([xs[0], xs[1], xs[0], xs[1]]),
                      np.array([ys[0], ys[0], ys[1], ys[1]]))
    return min(cx), max(cx), min(cy), max(cy)


def _rect(win, rid):
    r = win.map_view.item_rect(rid).normalized()
    return r.left(), r.right(), r.top(), r.bottom()


def test_place_in_sample_from_the_header_draws_the_two_together(cl_window):
    win, ids, _folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]
    assert win._place_in_sample(zoom, name="OR90", anchor=zone) is None
    (sample,) = win.project.samples
    refs = win.project.sources
    assert sample.name == "OR90" and refs[zone].sample == refs[zoom].sample == sample.sample_id
    p = refs[zoom].placement
    assert (p.relative_to, p.method, p.family) == (zone, "header", "translation")
    want = sf.from_stage(_field(win, zoom), _field(win, zone), zone)
    assert p.matrix == pytest.approx(want.matrix)
    assert all(p.sha256)                       # both files hashed before placing
    win._set_center_view("map")
    reasons = win.map_view.reasons()
    assert f"src:{zone}" not in reasons and f"src:{zoom}" not in reasons
    rows = ROWS - STRIP                        # the info strip is not painted
    field = _field(win, zoom)
    image = type(field)(name="i", values=np.zeros((rows, COLS)), frame=field.frame,
                        x_axis=field.x_axis, y_axis=field.y_axis[:rows])
    assert _rect(win, f"src:{zoom}") == pytest.approx(_edges(image, p.matrix))
    assert win.map_view.view.yInverted()


def test_a_pair_from_two_sessions_is_refused_with_its_reason_and_nothing_changes(cl_window):
    win, ids, folder = cl_window
    win.open_path(str(_write(folder, "zoom", stem="later", date="2021-12-01")))
    other = win.layer.source_id
    before = {sid: (r.sample, r.placement) for sid, r in win.project.sources.items()}
    reason = win._place_in_sample(other, name="OR90", anchor=ids["zone"])
    assert reason is not None and "another session" in reason
    assert win.project.samples == []
    assert {sid: (r.sample, r.placement) for sid, r in win.project.sources.items()} == before


def test_the_dialogs_refusal_reaches_the_status_bar(cl_window, monkeypatch):
    import dynamix.shell.main_window as mw

    win, ids, _folder = cl_window

    class _Dialog(_Fork):
        pass

    monkeypatch.setattr(mw, "PlaceInSampleDialog",
                        _Dialog({"sample": None, "name": "OR90", "anchor": ids["zoom"]}))
    win.layer_list.placeInSampleRequested.emit(ids["zoom"])          # relative to itself
    assert "itself" in win._status_message
    monkeypatch.setattr(mw, "PlaceInSampleDialog",
                        _Dialog({"sample": None, "name": "OR90", "anchor": ids["zone"]}))
    win.layer_list.placeInSampleRequested.emit(ids["zoom"])
    assert win.project.sources[ids["zoom"]].placement is not None


def test_the_dialog_offers_the_member_nearest_in_time(cl_window, tmp_path):
    win, ids, folder = cl_window
    assert win._place_in_sample(ids["zoom"], name="OR90", anchor=ids["zone"]) is None
    win.open_path(str(_write(folder, "zoom2")))
    zoom2 = win.layer.source_id
    dialog = win._place_in_sample_dialog(zoom2)
    sample = win.project.samples[0].sample_id
    dialog.set_sample(sample)
    assert dialog.choices() == {"sample": sample, "name": "", "anchor": ids["zoom"]}
    dialog.set_sample(None)                                  # a new sample: datasets in none
    assert dialog.choices()["anchor"] is None
    dialog.close()


def test_the_dataset_menu_places_and_removes(cl_window, qtbot):
    win, ids, _folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]

    def actions(sid):
        return {a.text(): a for a in win.layer_list._build_source_context_menu(sid).actions()}

    menu = actions(zoom)
    assert "Place in sample…" in menu and not menu["Remove placement"].isEnabled()
    asked = []
    win.layer_list.placeInSampleRequested.disconnect()
    win.layer_list.placeInSampleRequested.connect(asked.append)
    menu["Place in sample…"].trigger()
    assert asked == [zoom]
    assert win._place_in_sample(zoom, name="OR90", anchor=zone) is None
    menu = actions(zoom)
    assert menu["Remove placement"].isEnabled()
    win._set_center_view("map")
    menu["Remove placement"].trigger()
    refs = win.project.sources
    assert refs[zoom].placement is None and refs[zoom].sample == refs[zone].sample
    assert win.map_view.reasons().get(f"src:{zoom}") == "not tied to zone"
    actions(zoom)["Remove placement"].trigger()          # no link left: it leaves the sample
    assert refs[zoom].sample is None
    assert win.map_view.reasons().get(f"src:{zoom}") == "not placed in OR90"


def test_moving_a_placed_member_to_another_sample_leaves_its_old_anchor(cl_window):
    win, ids, folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]
    assert win._place_in_sample(zoom, name="OR90", anchor=zone) is None
    assert win._place_in_sample(zoom, name="OR86") is None
    refs = win.project.sources
    assert refs[zoom].placement is None
    assert refs[zone].sample == "smp0" and refs[zoom].sample == "smp1"


def _outline(win, roi):
    x, y = win.map_view._vectors[f"roi:{roi.roi_id}"][0].getData()
    return min(x), max(x), min(y), max(y)


def test_a_fork_and_a_region_of_a_placed_dataset_follow_it(cl_window, qtbot, monkeypatch):
    import dynamix.shell.main_window as mw

    win, ids, _folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]
    assert win._place_in_sample(zoom, name="OR90", anchor=zone) is None
    win.layer_list.select_layer(next(l.layer_id for l in win.project.layers
                                     if l.source_id == zoom and l.parent_id is None))
    roi = _save(win, row=10, col=12, h=20, w=24)
    monkeypatch.setattr(mw, "ForkDialog", _Fork({"name": "fork", "bands": [0], "vectors": False,
                                                 "nest": False, "temporary": True}))
    before = set(win.project.sources)
    win._on_fork_roi_requested(roi.roi_id)
    (fork,) = set(win.project.sources) - before
    link = win.project.sources[fork].placement
    assert (link.relative_to, link.method) == (zoom, "identity")
    assert win.project.sources[fork].sample == win.project.sources[zoom].sample
    win.layer_list.setCurrentItem(win.layer_list._roi_items[roi.roi_id])
    child = _roi_child(win, qtbot, "holder_measure")         # a region of the placed dataset
    result_fork = _fork(win, monkeypatch, child.layer_id)    # a fork of what the region shows
    assert (result_fork.placement.relative_to, result_fork.placement.method) == (zoom, "identity")
    win._set_center_view("map")
    matrix = win.project.sources[zoom].placement.matrix
    region = _edges(_field(win, fork), matrix)
    assert _rect(win, f"src:{fork}") == pytest.approx(region)
    assert _outline(win, roi) == pytest.approx(region)
    assert f"prod:{child.layer_id}" not in win.map_view.reasons()
    assert _rect(win, f"prod:{child.layer_id}") == pytest.approx(region)


def test_a_saved_project_reopens_with_its_placements_drawn(cl_window, tmp_path):
    from dynamix.model.projectfile import save_project

    win, ids, _folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]
    assert win._place_in_sample(zoom, name="OR90", anchor=zone) is None
    matrix = win.project.sources[zoom].placement.matrix
    path = save_project(win.project, tmp_path / "placed")
    win._open_project_path(path)
    refs = win.project.sources
    assert refs[zoom].placement.matrix == pytest.approx(matrix)
    assert refs[zoom].placement_aside == ""
    win._set_center_view("map")
    assert f"src:{zoom}" not in win.map_view.reasons()
    rows = ROWS - STRIP
    field = _field(win, zoom)
    image = type(field)(name="i", values=np.zeros((rows, COLS)), frame=field.frame,
                        x_axis=field.x_axis, y_axis=field.y_axis[:rows])
    assert _rect(win, f"src:{zoom}") == pytest.approx(_edges(image, matrix))


def test_a_placement_whose_anchor_is_missing_at_open_is_set_aside_and_said(cl_window,
                                                                           tmp_path):
    from dynamix.model.projectfile import save_project

    win, ids, folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]
    assert win._place_in_sample(zoom, name="OR90", anchor=zone) is None
    path = save_project(win.project, tmp_path / "placed")
    (folder / "zone.tif").unlink()
    win._open_project_path(path)
    ref = win.project.sources[zoom]
    assert ref.placement is not None and ref.placement_aside == "its anchor zone is missing"
    assert "placement of zoom set aside: its anchor zone is missing" in \
        win.strips.reading_label.text()
    win._set_center_view("map")
    assert f"src:{zoom}" not in win.map_view.reasons()      # on its own frame, its own group
    x = _field(win, zoom).x_axis
    assert win.map_view.item_rect(f"src:{zoom}").normalized().left() == pytest.approx(
        x[0] - 0.5 * (x[1] - x[0]))


def test_a_fork_saved_before_placements_lands_on_its_parent_at_open(cl_window, monkeypatch,
                                                                    tmp_path):
    import dynamix.shell.main_window as mw
    from PySide6 import QtWidgets

    from dynamix.model.projectfile import save_project

    win, ids, folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]
    assert win._place_in_sample(zoom, name="OR90", anchor=zone) is None
    win.layer_list.select_layer(next(l.layer_id for l in win.project.layers
                                     if l.source_id == zoom and l.parent_id is None))
    roi = _save(win, row=10, col=12, h=20, w=24)
    monkeypatch.setattr(mw, "ForkDialog", _Fork({"name": "fork", "bands": [0], "vectors": False,
                                                 "nest": False, "temporary": False}))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(folder / "fork.npz"), "")))
    before = set(win.project.sources)
    win._on_fork_roi_requested(roi.roi_id)
    (fork,) = set(win.project.sources) - before
    ref = win.project.sources[fork]
    ref.placement, ref.sample = None, None                 # as a fork saved before placements
    path = save_project(win.project, tmp_path / "older")
    win._open_project_path(path)
    ref = win.project.sources[fork]
    assert (ref.placement.relative_to, ref.placement.method) == (zoom, "identity")
    assert ref.sample == win.project.sources[zoom].sample


def test_the_bars_and_the_view_extent_go_through_the_placement(cl_window):
    win, ids, _folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]
    assert win._place_in_sample(zoom, name="OR90") is None
    assert win._place_in_sample(zone, sample_id="smp0") is None
    scale = (2.0, 0.0, 3.0, 0.0, 2.0, 4.0)
    sf.place(win.project, zoom, Placement(relative_to=zone, family="similarity",
                                          method="points", matrix=scale))
    master = next(l for l in win.project.layers if l.source_id == zoom and l.parent_id is None)
    win.layer_list.select_layer(master.layer_id)
    win.canvas.view.setRange(xRange=(0.0, 20.0), yRange=(0.0, 10.0), padding=0)
    (x0, x1), (y0, y1) = win.canvas.view.viewRange()
    own = win._canvas_map_rect()                       # on its own frame: no group shown yet
    win._set_center_view("map")
    assert win.map_view._pixel_metres == pytest.approx(2.0 * 0.15083e-6)
    rect = win._canvas_map_rect()
    want = sf.apply(scale, np.array([own.left(), own.right()]),
                    np.array([own.top(), own.bottom()]))
    assert (rect.left(), rect.right()) == pytest.approx(tuple(want[0]))
    assert (rect.top(), rect.bottom()) == pytest.approx(tuple(want[1]))
    win._canvas_show_map_rect(rect)
    (u0, u1), (v0, v1) = win.canvas.view.viewRange()
    assert (u0, u1, v0, v1) == pytest.approx((x0, x1, y0, y1))


def test_the_px_bar_reads_a_placed_pixel_in_the_unit_of_the_groups_frame(cl_window):
    """A member in nanometres placed in a group read in micrometres: the placement's linear
    part carries the unit, so a drawn pixel spans its own 150 nm on the Map."""
    from dynamix.core.frames import LocalFrame
    from dynamix.core.rasterfield import RasterField

    win, ids, _folder = cl_window
    zone = ids["zone"]
    x, y = 150.0 * np.arange(16.0), 150.0 * np.arange(12.0)
    win.load_field(RasterField(name="nm", values=np.zeros((12, 16)), x_axis=x, y_axis=y,
                               frame=LocalFrame(x0=0.0, y0=0.0, dx=150.0, dy=150.0,
                                                units="nm")), "/nonexistent/nm.tif")
    small = win.layer.source_id
    assert win._place_in_sample(zone, name="OR90") is None
    assert win._place_in_sample(small, sample_id="smp0") is None
    sf.place(win.project, small, Placement(relative_to=zone, family="similarity",
                                           method="points",
                                           matrix=(1e-3, 0.0, 3.0, 0.0, 1e-3, 4.0)))
    win._set_center_view("map")
    assert f"src:{small}" not in win.map_view.reasons()
    assert win.layer.source_id == small
    assert win.map_view._pixel_metres == pytest.approx(150e-9)


def test_a_group_whose_top_was_removed_keeps_a_loaded_members_frame(cl_window, monkeypatch):
    """Remove dataset keeps the dataset's record and the links onto it. With the sample's root in
    another group, the group reads in the frame of a member that is loaded: its unit and its
    rows downward."""
    win, ids, folder = cl_window
    zone, zoom = ids["zone"], ids["zoom"]
    monkeypatch.setitem(IMAGES, "wide", (4.0, (0.0, 0.0), "14:00:00"))
    win.open_path(str(_write(folder, "wide")))
    wide = win.layer.source_id
    assert win._place_in_sample(zoom, name="OR90", anchor=zone) is None
    assert win._place_in_sample(wide, sample_id="smp0", anchor=None) is None   # joins, untied
    win._set_center_view("map")
    assert win.map_view._group.group == zone and win.map_view.view.yInverted()
    win._on_remove_source_requested(zone, confirm=False)
    win._redraw_map()
    assert win.map_view._group.group == zoom
    assert win.map_view._group.frame is not None
    assert win.map_view.view.yInverted()
    assert win.map_view._unit_metres == pytest.approx(1e-6)
