# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The shell side of the ROI runner.

One coordinate system: every gesture, panel number and saved ROI is in FILE pixels; a display
picture is drawn over its native blocks and never analysed.
"""
from __future__ import annotations

import numpy as np
import pytest

from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField

pytestmark = pytest.mark.usefixtures("everything_sent_to_map")


def _picture(ny=10, nx=14, s=5, full=(50, 70), source="/nonexistent/pic.tif"):
    f = RasterField(name="pic@pic5", values=np.arange(ny * nx, dtype=float).reshape(ny, nx),
                    frame=LocalFrame(), x_axis=np.arange(nx, dtype=np.float64),
                    y_axis=np.arange(ny, dtype=np.float64))
    f.provenance.update({"display_stride": s, "full_dims": full, "source": source,
                         "window": {"row_off": 0, "col_off": 0}})
    return f


@pytest.fixture
def registered_builtins(clean_registry):
    from dynamix.devices import register_builtin_devices

    register_builtin_devices()
    return clean_registry


@pytest.fixture
def pic_window(qtbot, registered_builtins):
    from dynamix.shell.main_window import MainWindow

    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win.load_field(_picture(), "/nonexistent/pic.tif")
    return win


def test_roi_tool_seeds_its_box_in_file_pixels_on_a_picture(pic_window):
    """The ROI tool's seed box is centred in the FILE (50 x 70), not in the 10 x 14 picture."""
    pic_window._on_roi_tool_clicked()
    spec = pic_window.roi_panel.values()
    assert (spec["roi_h"], spec["roi_w"]) == (50, 50)
    assert (spec["roi_row"], spec["roi_col"]) == (0, 10)


def test_transect_on_a_picture_samples_the_blocks_under_its_file_pixel_line(pic_window,
                                                                              monkeypatch):
    """A transect's endpoints are FILE pixels; on a picture they sample the block-centre
    samples under them, with the distance axis in file pixels."""
    import dynamix.shell.main_window as mw
    from dynamix.model.project import TransectRecord

    got = {}

    class _Dialog:
        def __init__(self, dist, z, **kw):
            got["dist"], got["z"] = np.asarray(dist), np.asarray(z)

        def show(self):
            pass

        raise_ = activateWindow = show

    monkeypatch.setattr(mw, "ProfileDialog", _Dialog)
    # row 27 is the centre of block 5 (rows 25..29); cols 2 .. 67 are block centres 0 .. 13
    rec = TransectRecord(transect_id=1, a=(2.0, 27.0), b=(67.0, 27.0))
    pic_window._on_transect_plot_requested(rec)
    assert got["z"][0] == pytest.approx(5 * 14 + 0)          # picture[5, 0]
    assert got["z"][-1] == pytest.approx(5 * 14 + 13)        # picture[5, 13]
    assert got["dist"][-1] == pytest.approx(65.0)            # file pixels, not samples


def test_the_reported_misplacement_is_gone_roi_numbers_stay_file_pixels(pic_window):
    """On the picture the box's numbers ARE file pixels -- nothing multiplies them by the
    stride, so a box cannot land stride-x off."""
    # Only the recipe is under test: no worker (the fixture's source does not exist, and an
    # in-flight worker's error would land in a LATER test's event loop).
    pic_window._start_worker = lambda: None
    pic_window._on_roi_create({"roi_row": 12, "roi_col": 23, "roi_h": 16, "roi_w": 20,
                               "boundary": "auto"})
    step = next(r for r in pic_window.layer.chain.steps if r.device == "wtmm2d_roi")
    assert (step.params["roi_row"], step.params["roi_col"]) == (12, 23)
    assert (step.params["roi_h"], step.params["roi_w"]) == (16, 20)


def test_a_tool_dropped_on_the_picture_without_an_roi_reads_the_whole_file(pic_window, qtbot):
    """No tool runs on the picture itself: a drop with no ROI spawns a child over the whole
    file, which the region runner reads at native resolution."""
    pic_window._start_worker = lambda: None
    master = pic_window.layer
    _drop(pic_window, qtbot, "holder_measure")
    child = pic_window.layer
    assert child is not master and child.parent_id == master.layer_id
    assert child.tags["roi.window"] == "0,0,50,70"            # the file, not the 10 x 14 picture


def test_the_pixels_a_tool_reads_are_its_region_else_the_file():
    from dynamix.core.pointset import PointSet
    from dynamix.model.chain import Chain
    from dynamix.model.layer import Layer
    from dynamix.shell.main_window import _read_shape

    roi = Layer(layer_id=1, name="c", source_id="s", chain=Chain(()),
                tags={"roi.window": "3,4,16,20"})
    plain = Layer(layer_id=2, name="m", source_id="s", chain=Chain(()))
    assert _read_shape(roi, _picture()) == (16, 20)
    assert _read_shape(plain, _picture()) == (50, 70)          # the file, not the picture
    assert _read_shape(plain, PointSet(lon=np.zeros(3), lat=np.zeros(3))) == (0, 0)


def test_a_drop_over_the_pixel_limit_waits_for_run_then_runs_native(real_pic_window, qtbot,
                                                                    monkeypatch):
    import dynamix.shell.main_window as mw

    win = real_pic_window
    monkeypatch.setattr(mw, "_AUTO_RUN_MAX_PX", 100)          # the 64 x 80 file is "big"
    notes = []
    win._notify = lambda msg, *a, **k: notes.append(msg)
    master = win.layer
    _drop(win, qtbot, "holder_measure")
    child = win.layer
    assert child is not master and child.tags["roi.window"] == "0,0,64,80"
    assert child.layer_id in win._pending_layers and win.run_button.isEnabled()
    assert not win.is_computing
    assert any("64 × 80" in n and "Run" in n for n in notes)
    # selecting away and back does not start it either
    win.layer_list.select_layer(master.layer_id)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)   # the master's own resolve
    win.layer_list.select_layer(child.layer_id)
    assert not win.is_computing and child.layer_id in win._pending_layers
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win._run_transforms()
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    assert win._active_result["_shape"] == (64, 80)
    assert child.layer_id not in win._pending_layers


def test_a_drop_under_the_pixel_limit_computes_at_once(real_pic_window, qtbot):
    win = real_pic_window
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, "holder_measure")
    assert win.layer.layer_id not in win._pending_layers
    assert win._active_result["_shape"] == (64, 80)


def test_a_small_roi_on_a_big_file_computes_at_once(real_pic_window, qtbot, monkeypatch):
    """The limit is on the pixels the tool reads: the ROI's, not the file's."""
    import dynamix.shell.main_window as mw

    win = real_pic_window
    monkeypatch.setattr(mw, "_AUTO_RUN_MAX_PX", 1000)         # file 5120 px > 1000 > ROI 320
    win._on_roi_save({"roi_row": 20, "roi_col": 24, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, "holder_measure")
    assert win.layer.layer_id not in win._pending_layers


def test_an_auto_run_edit_over_the_pixel_limit_waits_for_run(plain_window, qtbot,
                                                              monkeypatch):
    import dynamix.shell.main_window as mw

    win = plain_window
    child = _whole_field_child(win, qtbot, "cdf_edges")
    monkeypatch.setattr(mw, "_AUTO_RUN_MAX_PX", 100)          # the 40 x 50 field is "big"
    win._auto_run_action.setChecked(True)
    i = win._names.index("cdf_edges")
    win._on_param_changed(i, "n_levels", 3)
    assert child.layer_id in win._pending_layers and not win.is_computing


def _drop(win, qtbot, device):
    from dynamix.model.device import defaults_for, get_device

    desc = [{"device": device, "params": defaults_for(get_device(device))}]
    win.strips.set_steps(desc, field=win.field)
    win._on_chain_edited(desc)
    qtbot.wait(30)                                    # the fork spawns one tick later


def test_save_roi_stores_the_file_rect_on_the_source_and_makes_it_active(pic_window):
    master = pic_window.layer
    pic_window._on_roi_save({"roi_row": 12, "roi_col": 23, "roi_h": 16, "roi_w": 20,
                             "boundary": "auto"})
    (roi,) = pic_window.project.rois
    assert (roi.row, roi.col, roi.h, roi.w) == (12, 23, 16, 20)
    assert roi.source_id == master.source_id and roi.label == "A"
    assert pic_window._active_roi_id == roi.roi_id
    assert pic_window.roi_panel.saved_list.count() == 1
    pic_window._on_roi_save({"roi_row": 0, "roi_col": 0, "roi_h": 8, "roi_w": 8,
                             "boundary": "auto"})
    assert [r.label for r in pic_window.project.rois] == ["A", "B"]
    assert pic_window._active_roi_id == pic_window.project.rois[1].roi_id
    x, _ = pic_window.canvas.saved_roi_item.getData()
    assert 22.5 in set(np.asarray(x)[np.isfinite(x)].tolist())       # A's left edge, file px


def test_a_tool_dropped_with_an_active_roi_spawns_its_result_child_on_that_roi(pic_window,
                                                                             qtbot):
    pic_window._start_worker = lambda: None
    pic_window._on_roi_save({"roi_row": 12, "roi_col": 23, "roi_h": 16, "roi_w": 20,
                             "boundary": "auto"})
    roi = pic_window.project.rois[0]
    _drop(pic_window, qtbot, "holder_measure")
    child = pic_window.layer
    assert child.parent_id is not None
    assert child.tags.get("roi.window") == "12,23,16,20"
    assert child.roi_id == roi.roi_id
    assert child.name.endswith("@A")
    assert [s.device for s in child.chain.steps] == ["holder_measure"]


def test_activation_and_deactivation_follow_the_panel(pic_window, qtbot):
    pic_window._on_roi_save({"roi_row": 12, "roi_col": 23, "roi_h": 16, "roi_w": 20,
                             "boundary": "auto"})
    pic_window._on_roi_save({"roi_row": 0, "roi_col": 0, "roi_h": 8, "roi_w": 8,
                             "boundary": "auto"})
    first = pic_window.project.rois[0].roi_id
    pic_window.roi_panel.roiActivated.emit(first)
    assert pic_window._active_roi_id == first
    pic_window.roi_panel.roiActivated.emit("")          # the panel's Deselect
    assert pic_window._active_roi_id is None
    pic_window._start_worker = lambda: None             # the fixture's file does not exist
    _drop(pic_window, qtbot, "holder_measure")          # no ROI active: the whole file
    assert pic_window.layer.tags["roi.window"] == "0,0,50,70"
    assert pic_window.layer.roi_id is None


def test_the_legacy_one_click_also_saves_the_roi_it_runs_on(pic_window):
    pic_window._start_worker = lambda: None
    pic_window._on_roi_create({"roi_row": 12, "roi_col": 23, "roi_h": 16, "roi_w": 20,
                               "boundary": "auto"})
    (roi,) = pic_window.project.rois
    assert (roi.row, roi.col, roi.h, roi.w) == (12, 23, 16, 20)
    assert pic_window.layer.roi_id == roi.roi_id


@pytest.fixture
def real_pic_window(qtbot, registered_builtins, tmp_path):
    """A picture of a REAL GeoTIFF, so the worker's ROI runner can read native pixels."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from dynamix.roi.picture import read_picture
    from dynamix.shell.main_window import MainWindow

    v = np.random.default_rng(2).standard_normal((64, 80)).cumsum(0).cumsum(1)
    path = tmp_path / "r.tif"
    with rasterio.open(path, "w", driver="GTiff", height=64, width=80, count=1,
                       dtype="float32", crs="EPSG:32615",
                       transform=from_origin(500000.0, 3200000.0, 2.0, 2.0)) as d:
        d.write(v.astype(np.float32), 1)
    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win.load_field(read_picture(path, max_dim=16), str(path))
    return win


@pytest.mark.parametrize("roi", [(2, 3, 4, 5), (20, 24, 16, 20)])
def test_a_child_dataset_of_a_picture_holds_the_native_pixels_under_the_roi(real_pic_window,
                                                                            roi):
    """The ROI's numbers are FILE pixels on a picture: the child reads the file there, at
    native resolution -- inside the picture's own (small) array size or beyond it."""
    import rasterio

    win = real_pic_window
    master = win.layer
    with rasterio.open(win.project.sources[master.source_id].path) as ds:
        native = ds.read(1).astype(np.float64)
        x0, y0 = ds.xy(0, 0)
    r, c, h, w = roi
    win._on_roi_child_create({"roi_row": r, "roi_col": c, "roi_h": h, "roi_w": w,
                              "boundary": "auto"})
    child = win.layer
    assert child is not master and child.tags["roi.window"] == f"{r},{c},{h},{w}"
    f = win._fields[child.layer_id]
    np.testing.assert_array_equal(np.asarray(f.values), native[r:r + h, c:c + w])
    assert f.x_axis[0] == pytest.approx(x0 + 2.0 * c)            # 2 m pixels (the fixture)
    assert f.y_axis[0] == pytest.approx(y0 - 2.0 * r)


def test_an_roi_hmap_is_shown_pinned_at_the_roi(real_pic_window, qtbot):
    win = real_pic_window
    win._on_roi_save({"roi_row": 20, "roi_col": 24, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, "holder_measure")
    qtbot.wait(50)
    r = win.canvas.image_item.mapRectToView(win.canvas.image_item.boundingRect())
    assert (r.x(), r.y(), r.width(), r.height()) == (23.5, 19.5, 20.0, 16.0)
    assert win.canvas._field.values.shape == (16, 20)
    assert win.canvas._product is None                    # the result replaces the dataset image


def test_roi_edge_extrema_are_drawn_over_the_roi_on_the_picture(real_pic_window, qtbot):
    """An ROI edge result is ROI-local; its pixel overlay must sit on the ROI's FILE pixels
    over the picture (display_offset = the ROI origin, the picture's window being (0, 0))."""
    win = real_pic_window
    win._on_roi_save({"roi_row": 20, "roi_col": 24, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, "cdf_edges")
    qtbot.wait(50)
    item = win.canvas.extrema_raster_item
    r = item.mapRectToView(item.boundingRect())
    assert (r.x(), r.y()) == (23.5, 19.5)
    assert (r.width(), r.height()) == (20.0, 16.0)


class _NoMarginPlugin:
    """An outside plugin that declares no roi_margin."""
    name = "no_margin_plugin"
    params = ()

    def compute(self, field, params, *, progress=None):
        v = np.asarray(field.values)
        return {"raster_out": v.copy(), "extrema": [], "chains": [], "_shape": v.shape}

    def cache_key(self, source_id, params):
        return f"nmp:{source_id}"


def test_an_undeclared_plugin_on_an_roi_runs_and_the_window_says_so(real_pic_window, qtbot):
    from dynamix.model.chain import Chain, DeviceRef
    from dynamix.model.device import register_device

    win = real_pic_window
    register_device(_NoMarginPlugin())
    notes = []
    win._notify = lambda msg, *a, **k: notes.append(msg)
    master = win.layer
    layer = win.project.add_layer("plugin @A", master.source_id,
                                  Chain((DeviceRef("no_margin_plugin", {}),)),
                                  parent_id=master.layer_id, tags={"roi.window": "20,24,16,20"})
    win.add_layer_row(layer, win._fields.get(master.layer_id, win.field))
    with qtbot.waitSignal(win.resolved, timeout=60000) as sig:
        win.layer_list.select_layer(layer.layer_id)
    assert sig.args[0].result["_roi"]["margin_declared"] is False
    assert any("margin" in n for n in notes)


def test_the_vector_scene_gets_an_roi_result_on_the_rois_own_grid(real_pic_window, qtbot):
    """The scene places result pixels as field.x_axis[cols]; an ROI result's cols are
    ROI-LOCAL, so its entry must carry a field on the ROI's own grid (native values + axes)
    and an ROI outline in that grid -- never the parent picture indexed by local pixels."""
    from unittest.mock import MagicMock

    win = real_pic_window
    win._on_roi_save({"roi_row": 20, "roi_col": 24, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    with qtbot.waitSignal(win.resolved, timeout=60000) as sig:
        _drop(win, qtbot, "holder_measure")
    res = sig.args[0].result
    captured = []
    win._arrangement = MagicMock()
    win._arrangement.set_layers.side_effect = captured.extend
    win._sync_arrangement(frame_mode=True)
    entry = next(e for e in captured if e["layer"] is win.layer)
    assert entry["field"].values.shape == (16, 20)
    np.testing.assert_allclose(entry["field"].x_axis, res["_roi_axes"][0])
    assert entry["result"]["_roi"]["roi"] == (0, 0, 16, 20)
    assert entry["drape"].shape == (16, 20)


def test_repeated_scene_syncs_hand_over_the_same_roi_entry_objects(real_pic_window, qtbot):
    """The scene rebuilds a layer's actors whenever id(result) changes: the ROI-grid entry
    must be memoised per cached result, or every resync would redraw the ROI child."""
    from unittest.mock import MagicMock

    win = real_pic_window
    win._on_roi_save({"roi_row": 20, "roi_col": 24, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, "holder_measure")
    seen = []
    win._arrangement = MagicMock()
    win._arrangement.set_layers.side_effect = lambda e: seen.append(
        next(x for x in e if x["layer"] is win.layer))
    win._sync_arrangement(frame_mode=True)
    win._sync_arrangement(frame_mode=True)
    assert seen[0]["result"] is seen[1]["result"]
    assert seen[0]["field"] is seen[1]["field"]


# ------------------------------------------- Backproject + reference on a picture

def test_backproject_targets_a_pictures_file_grid(tmp_path):
    """Final review: a picture target stamped its SAMPLE grid (nx = samples,
    dx = s x native), so backprojected points landed s x off on the file-pixel canvas."""
    from dynamix.roi.picture import read_picture
    from dynamix.shell.main_window import MainWindow

    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    path = tmp_path / "t.tif"
    with rasterio.open(path, "w", driver="GTiff", height=48, width=69, count=1,
                       dtype="float32", crs="EPSG:32615",
                       transform=from_origin(500000.0, 3200000.0, 2.0, 2.0)) as d:
        d.write(np.zeros((48, 69), dtype=np.float32), 1)
    sc = MainWindow._backproject_scalars_for(read_picture(path, max_dim=16))
    assert (sc["_target_nx"], sc["_target_ny"]) == (69, 48)
    assert sc["_target_dx"] == pytest.approx(2.0) and sc["_target_dy"] == pytest.approx(-2.0)
    assert sc["_target_x0"] == pytest.approx(500001.0)
    assert sc["_target_y0"] == pytest.approx(3199999.0)


def test_reference_inside_count_uses_the_files_extent_on_a_picture(real_pic_window):
    """The vertices are now FILE pixels; the 'how much can this raster show' count must use
    the file's extent, not the picture's sample count."""
    from dynamix.geo.vectors import Feature, VectorLayer

    win = real_pic_window                                  # 64 x 80 file, stride 5 picture
    x, y = 500000.0 + 2.0 * (70 + 0.5), 3200000.0 - 2.0 * (50 + 0.5)   # file col 70, row 50
    rec = win.project.add_reference_layer("/nonexistent/seeps.shp", name="seeps")
    win._reference_layers[rec.ref_id] = VectorLayer(
        name="seeps", kind="point", crs="EPSG:32615",
        features=[Feature(parts=[np.array([[x, y]])])], bounds=(x, y, x, y))
    win._push_reference_layers()
    assert win._reference_inside[rec.ref_id] == (1, 1)
    (pt,) = win._reference_pixels[rec.ref_id][0]
    assert tuple(pt[0]) == pytest.approx((70.0, 50.0))


# ------------------------------------------- Any tool on the active ROI

@pytest.fixture
def plain_window(qtbot, registered_builtins, tmp_path):
    """A small raster loaded WHOLE (no picture) -- ROIs work the same on it."""
    from dynamix.shell.main_window import MainWindow

    v = np.random.default_rng(4).standard_normal((40, 50)).cumsum(0)
    f = RasterField(name="plain", values=v, frame=LocalFrame(), x_axis=np.arange(50.0),
                    y_axis=np.arange(40.0))
    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win.load_field(f, "/nonexistent/plain.npz")
    return win


@pytest.mark.parametrize("fixture", ["pic_window", "plain_window"])
def test_a_non_primary_analyzer_dropped_with_an_roi_active_runs_on_that_roi(fixture, request,
                                                                          qtbot):
    """Final review: pca/tucker are not 'primary analyzers', so they never forked
    -- on a picture the drop errored, on a whole-loaded file it silently ran on the WHOLE
    field. With an ROI active, any analyzing transform spawns on the ROI."""
    win = request.getfixturevalue(fixture)
    win._start_worker = lambda: None
    master = win.layer
    win._on_roi_save({"roi_row": 4, "roi_col": 5, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    _drop(win, qtbot, "pca")
    child = win.layer
    assert child is not master and child.parent_id == master.layer_id
    assert child.tags.get("roi.window") == "4,5,16,20" and child.name.endswith("@A")
    assert [s.device for s in master.chain.steps] == []          # the master is untouched


def test_a_field_stage_alone_on_a_picture_is_refused_with_how_to(pic_window, qtbot):
    win = pic_window
    notes = []
    win._notify = lambda msg, *a, **k: notes.append(msg)
    master = win.layer
    win._on_roi_save({"roi_row": 4, "roi_col": 5, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    n = len(win.project.layers)
    _drop(win, qtbot, "noise")
    assert len(win.project.layers) == n
    assert [s.device for s in master.chain.steps] == []
    assert any("analyzer" in m for m in notes)


# ------------------------------------------- Removing a result takes its drawing with it

def _overlay_counts(canvas):
    """How much of a result's overlay is still drawn: extrema raster pixels, extrema points,
    chain-trail points."""
    img = canvas.extrema_raster_item.image
    ex, _ = canvas.extrema_item.getData()
    hx, _ = canvas.hchain_item.getData()
    return (0 if img is None else int(np.count_nonzero(np.nan_to_num(img))),
            0 if ex is None else len(ex), 0 if hx is None else len(hx))


@pytest.mark.parametrize("fixture", ["real_pic_window", "plain_window"])
def test_removing_an_roi_result_takes_its_overlay_off_the_canvas(fixture, request, qtbot):
    """Removing ``cdf_edges @A`` selects the parent, whose (empty-chain) result carries no
    extrema -- the removed child's extrema and trails must not stay drawn over it."""
    win = request.getfixturevalue(fixture)
    win._on_roi_save({"roi_row": 4, "roi_col": 5, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, "cdf_edges")
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    child = win.layer
    assert _overlay_counts(win.canvas) != (0, 0, 0)            # the child is drawn
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win._on_remove_requested(child.layer_id)
    assert win.layer is not child
    assert _overlay_counts(win.canvas) == (0, 0, 0)
    assert win.canvas._pick_chains is None


def test_an_extrema_less_landing_behind_the_vector_view_clears_on_flip_back(plain_window,
                                                                           qtbot):
    """The canvas is not redrawn while the Vector view is up; a landing with no extrema must
    still leave it clean when the user flips back."""
    from PySide6 import QtWidgets

    win = plain_window
    win._on_roi_save({"roi_row": 4, "roi_col": 5, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, "cdf_edges")
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    child = win.layer
    stand_in = QtWidgets.QWidget()                     # stands in for the Vector view's 3-D scene
    win._center_stack.addWidget(stand_in)
    win._center_stack.setCurrentWidget(stand_in)
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win._on_remove_requested(child.layer_id)
    win._center_stack.setCurrentIndex(0)
    win._redraw_canvas_overlay_if_dirty()
    assert _overlay_counts(win.canvas) == (0, 0, 0)


# ------------------------------------------- The ROI panel closes

def test_the_roi_panels_close_button_hides_it_and_clears_only_the_drawn_box(pic_window):
    """× hides the panel, takes the unsaved amber box off the canvas and disarms a pending
    Place box; the saved ROIs and the active one are untouched."""
    win = pic_window
    win._on_roi_save({"roi_row": 12, "roi_col": 23, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    active = win._active_roi_id
    win._on_roi_tool_clicked()
    win.roi_panel.place_button.click()
    assert not win.roi_panel.isHidden()
    x, _ = win.canvas.roi_band_item.getData()
    assert x is not None and len(x)                        # the drawn box is up
    win.roi_panel.close_button.click()
    assert win.roi_panel.isHidden()
    x, _ = win.canvas.roi_band_item.getData()
    assert x is None or len(x) == 0
    assert win.canvas._roi_place is None
    assert win._active_roi_id == active and len(win.project.rois) == 1


# ------------------------------------------- Switching what a tool shows never recomputes

def test_flipping_show_redraws_from_the_cache_without_a_worker_or_a_pending_run(
        plain_window, qtbot):
    """cdf_edges' Show (edges -> filtered) is a display choice. With auto-run
    OFF (the case that used to demand a manual Run) the flip is drawn at once from the cache."""
    win = plain_window
    win._on_roi_save({"roi_row": 4, "roi_col": 5, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, "cdf_edges")
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    win._auto_run_action.setChecked(False)
    misses = win.cache.misses
    i = win._names.index("cdf_edges")
    with qtbot.waitSignal(win.resolved, timeout=5000):
        win._on_param_changed(i, "show", "filtered")
    assert win._thread is None and not win.is_computing
    assert win.layer.layer_id not in win._pending_layers
    assert win.cache.misses == misses
    np.testing.assert_array_equal(win.canvas._field.values, win._active_result["filtered"])


# ------------------------------------------- The dataset never takes an analyzer directly

def test_tucker_dropped_on_the_dataset_without_an_roi_spawns_a_child(plain_window, qtbot):
    """After the dataset-row merge: tucker_havok dropped on the dataset with no ROI replaced the
    dataset -- the analyzer fork only knew the primary analyzers, and the any-analyzer spawn
    only ran with an ROI active. The master is the raw dataset; every analysis is a child."""
    win = plain_window
    win._start_worker = lambda: None
    master = win.layer
    assert win._active_roi_for(master.source_id) is None
    _drop(win, qtbot, "tucker_havok")
    child = win.layer
    assert child is not master and child.parent_id == master.layer_id
    assert child.name == f"{master.name} · tucker_havok"
    assert not child.tags.get("roi.window")
    assert [s.device for s in child.chain.steps] == ["tucker_havok"]
    assert [s.device for s in master.chain.steps] == []          # the dataset stays raw


def test_flipping_back_from_the_vector_view_before_any_result_does_not_raise(
        qtbot, registered_builtins):
    """``_canvas_overlay_dirty`` was only ever set by a landing or a project open, so a fresh
    window (every devloop rebuild) flipping back from the Vector view raised AttributeError."""
    from dynamix.shell.main_window import MainWindow

    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win._redraw_canvas_overlay_if_dirty()


# ------------------------------------------- ROI rows drive which region a tool runs on

def _save(win, row=4, col=5, h=16, w=20):
    win._on_roi_save({"roi_row": row, "roi_col": col, "roi_h": h, "roi_w": w,
                      "boundary": "auto"})
    return win.project.rois[-1]


def test_saving_an_roi_selects_its_row_and_makes_it_active(plain_window):
    win = plain_window
    roi = _save(win)
    item = win.layer_list.currentItem()
    assert item is win.layer_list._roi_items[roi.roi_id]
    assert win._active_roi_id == roi.roi_id


def test_selecting_an_roi_row_then_dropping_runs_on_that_roi(plain_window, qtbot):
    win = plain_window
    win._start_worker = lambda: None
    a = _save(win)
    _save(win, row=20, col=22, h=12, w=12)                   # B is now active
    win.layer_list.setCurrentItem(win.layer_list._roi_items[a.roi_id])
    assert win._active_roi_id == a.roi_id
    _drop(win, qtbot, "tucker_havok")
    child = win.layer
    assert child.name.endswith("@A") and child.tags.get("roi.window") == "4,5,16,20"
    assert win.layer_list._layer_items[child.layer_id].parent() is \
        win.layer_list._roi_items[a.roi_id]


def test_selecting_the_dataset_row_runs_the_next_tool_on_the_whole_field(plain_window, qtbot):
    """The dataset row means the whole field -- it replaces the panel's Deselect."""
    win = plain_window
    win._start_worker = lambda: None
    master = win.layer
    _save(win)
    win.layer_list.setCurrentItem(win.layer_list.topLevelItem(0))
    assert win._active_roi_id is None
    _drop(win, qtbot, "tucker_havok")
    child = win.layer
    assert child.parent_id == master.layer_id and not child.tags.get("roi.window")


def test_hiding_an_roi_row_takes_only_its_outline_off_the_canvas(plain_window):
    win = plain_window
    a = _save(win)
    b = _save(win, row=20, col=22, h=12, w=12)
    win.layer_list._roi_rows[a.roi_id].hide_button.click()
    assert a.visible is False and b.visible is True
    xs = []
    for item in (win.canvas.saved_roi_item, win.canvas.active_roi_item):
        x, _ = item.getData()
        if x is not None:
            xs += [v for v in np.asarray(x) if np.isfinite(v)]
    assert b.col - 0.5 in xs and a.col - 0.5 not in xs


# ------------------------------------------- H never cascades -- each row hides its own drawing

def _roi_child(win, qtbot, device="cdf_edges"):
    with qtbot.waitSignal(win.resolved, timeout=60000):
        _drop(win, qtbot, device)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    return win.layer


def test_the_dataset_rows_h_hides_the_raster_but_not_an_roi_results_drawing(plain_window,
                                                                            qtbot):
    win = plain_window
    roi = _save(win)
    child = _roi_child(win, qtbot)
    drawn = _overlay_counts(win.canvas)
    assert drawn != (0, 0, 0)
    win._on_source_hide_toggled(child.source_id, True)
    assert child.visible is True
    assert _overlay_counts(win.canvas) == drawn                 # the result stays drawn


def test_the_roi_rows_h_leaves_the_results_on_it_drawn(plain_window, qtbot):
    win = plain_window
    roi = _save(win)
    child = _roi_child(win, qtbot)
    drawn = _overlay_counts(win.canvas)
    win.layer_list._roi_rows[roi.roi_id].hide_button.click()
    assert roi.visible is False and child.visible is True
    assert _overlay_counts(win.canvas) == drawn


def test_hiding_a_result_leaves_its_sibling_and_the_dataset_visible(plain_window, qtbot):
    win = plain_window
    master = win.layer
    a = _save(win)
    first = _roi_child(win, qtbot)
    win.layer_list.select_roi(a.roi_id)
    second = _roi_child(win, qtbot, "pm_edges")
    win._on_hide_toggled(first.layer_id, True)
    assert first.visible is False
    assert second.visible is True and master.visible is True
    assert _overlay_counts(win.canvas) != (0, 0, 0)            # second (active) still drawn


# ------------------------------------------- Delete layer / and children / ROI / many

def _whole_field_child(win, qtbot, device="cdf_edges"):
    win.layer_list.select_layer(win.project.layers[0].layer_id)
    return _roi_child(win, qtbot, device)


def test_delete_layer_moves_its_children_up_to_its_parent(plain_window, qtbot):
    win = plain_window
    master = win.layer
    first = _whole_field_child(win, qtbot)
    win._on_refined_run(first.layer_id)
    grandchild = next(l for l in win.project.layers if l.parent_id == first.layer_id)
    win._on_remove_layer_only_requested(first.layer_id)
    assert first not in win.project.layers and grandchild in win.project.layers
    assert grandchild.parent_id == master.layer_id
    assert win.layer_list._layer_items[grandchild.layer_id].parent() is \
        win.layer_list.topLevelItem(0)


def test_an_roi_that_still_has_results_is_not_deleted(plain_window, qtbot):
    win = plain_window
    notes = []
    win._notify = lambda msg, *a, **k: notes.append(msg)
    roi = _save(win)
    child = _roi_child(win, qtbot)
    win._on_remove_roi_requested(roi.roi_id)
    assert roi in win.project.rois and roi.roi_id in win.layer_list._roi_items
    assert any(child.name in n for n in notes)


def test_an_roi_without_results_is_deleted(plain_window):
    win = plain_window
    roi = _save(win)
    win._on_remove_roi_requested(roi.roi_id)
    assert roi not in win.project.rois
    assert roi.roi_id not in win.layer_list._roi_items
    assert win._active_roi_id is None


def test_deleting_several_rows_asks_once_and_takes_an_roi_with_its_results(plain_window, qtbot,
                                                                         monkeypatch):
    from PySide6 import QtWidgets

    win = plain_window
    asked = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: asked.append(a) or QtWidgets.QMessageBox.Yes)
    one = _whole_field_child(win, qtbot)
    roi = _save(win)
    on_roi = _roi_child(win, qtbot)
    win._on_remove_many_requested([one.layer_id, on_roi.layer_id], [roi.roi_id], [])
    assert len(asked) == 1
    assert one not in win.project.layers and on_roi not in win.project.layers
    assert roi not in win.project.rois


def test_deleting_several_empty_rois_at_once_takes_them_all(plain_window, monkeypatch):
    from PySide6 import QtWidgets

    win = plain_window
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        lambda *a, **k: QtWidgets.QMessageBox.Yes)
    rois = [_save(win), _save(win, row=20, col=22, h=12, w=12), _save(win, row=2, col=30,
                                                                     h=10, w=10)]
    win._on_remove_many_requested([], [r.roi_id for r in rois], [])
    assert win.project.rois == []


# ------------------------------------------- the dataset's H hides the dataset, not a result's raster

class _ArrangementStub:
    """Stands in for the Vector view: captures the entries the window would draw."""

    def __init__(self):
        self.entries = None

    def set_layers(self, entries):
        self.entries = entries


def test_hiding_the_dataset_keeps_a_results_own_raster(plain_window, qtbot):
    """A whole-field tucker child shows its reconstruction; hiding the DATASET hid it too (the
    image followed the dataset's flag whatever it showed). The dataset's H hides the dataset's
    raster; a result's own raster follows the result's H."""
    win = plain_window
    master = win.layer
    child = _whole_field_child(win, qtbot, "tucker_havok")
    assert win.layer is child and win._holder_raster_ref is not None   # its recon is up
    win._on_source_hide_toggled(master.source_id, True)
    assert win.canvas.image_item.isVisible()
    stub = _ArrangementStub()
    win._arrangement = stub
    win._sync_arrangement(frame_mode=True)                  # the Vector view's own placement
    shown = {e["layer"].layer_id: e["show_raster"] for e in stub.entries}
    assert shown[child.layer_id] is True                    # the recon drape stays
    assert shown[master.layer_id] is False                  # the dataset's own raster goes


def test_hiding_the_dataset_still_hides_it_under_an_extrema_only_result(plain_window, qtbot):
    win = plain_window
    master = win.layer
    child = _whole_field_child(win, qtbot, "cdf_edges")     # Show = edges: no raster product
    assert win.layer is child and win._holder_raster_ref is None
    win._on_source_hide_toggled(master.source_id, True)
    assert not win.canvas.image_item.isVisible()            # the dataset's raster is hidden
    assert _overlay_counts(win.canvas) != (0, 0, 0)          # the result's extrema stay


def test_stepping_tucker_components_relabels_the_row_and_never_recomputes(plain_window, qtbot):
    win = plain_window
    child = _whole_field_child(win, qtbot, "tucker_havok")
    misses = win.cache.misses
    i = win._names.index("tucker_havok")
    win._on_param_changed(i, "show", "component")
    win._on_param_changed(i, "component", 2)
    assert win.cache.misses == misses
    text = win.layer_list.layer_text(child.layer_id)
    assert "· C2 (" in text and text.endswith("%)")
    np.testing.assert_array_equal(win.canvas._field.values,
                                  win._active_result["tucker_components"][1])


def test_ssa2d_on_the_dataset_labels_its_row_from_the_tool(plain_window, qtbot):
    win = plain_window
    child = _whole_field_child(win, qtbot, "ssa2d")
    i = win._names.index("ssa2d")
    win._on_param_changed(i, "show", "component")
    win._on_param_changed(i, "component", 2)
    assert "· C2 (" in win.layer_list.layer_text(child.layer_id)
    win._on_param_changed(i, "show", "residual")
    win._on_param_changed(i, "group", "1")
    assert "· data − [1] (" in win.layer_list.layer_text(child.layer_id)


def test_the_components_window_and_the_group_knob_drive_each_other(plain_window, qtbot):
    """"Components…" opens the grouping aids on the active decomposition. Picking C1 writes
    Group = "1" into the knob, and with Show = residual the canvas shows the data minus C1
    from the cache (no worker). Typing into the knob moves the window's picks."""
    win = plain_window
    assert not win._components_button.isEnabled()
    child = _whole_field_child(win, qtbot, "ssa2d")
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    assert win._components_button.isEnabled()
    i = win._names.index("ssa2d")
    win._on_param_changed(i, "show", "residual")
    win._components_button.click()
    cw = win._components_window
    comps = win._active_result["ssa_components"]
    assert cw is not None and cw._list.count() == len(comps)
    assert cw._wplot.isVisible()
    misses = win.cache.misses
    cw._list.clearSelection()
    cw._list.item(0).setSelected(True)
    assert win._params[i]["group"] == "1"
    assert win.strips.strip(i)._params["group"] == "1"
    assert win._thread is None and win.cache.misses == misses
    assert "· data − [1] (" in win.layer_list.layer_text(child.layer_id)
    data = win._active_result["ssa_recon"] + win._active_result["ssa_residual"]
    np.testing.assert_allclose(win._active_result["raster_out"], data - comps[0])
    win.strips.strip(i)._on_control_changed("group", "2-3")
    assert cw._selected() == [1, 2]
    win._on_param_changed(i, "show", "component")
    assert "'component'" in cw._hint.text()


@pytest.mark.parametrize("tool", ["tucker_HOOI_HOSVD", "tucker_havok"])
def test_the_components_window_follows_tucker_orientation(plain_window, qtbot, tool):
    win = plain_window
    _whole_field_child(win, qtbot, tool)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    i = win._names.index(tool)
    win._components_button.click()
    cw = win._components_window
    assert cw.components is win._active_result["tucker_components"]
    assert not cw._wplot.isVisible() and cw._kind_combo.isHidden()
    win._on_param_changed(i, "pairs", "combined")
    assert cw.components is win._active_result["tucker_combined_components"]


# ------------------------------------------- Derivative datasets

class _Fork:
    """Stands in for ForkDialog: accepts at once with fixed choices; records what it offered."""
    offered = {}

    def __init__(self, choices):
        self._choices = choices

    def __call__(self, **kw):
        _Fork.offered = kw
        return self

    def exec(self):
        return 1

    def choices(self):
        return dict(self._choices)


def _fork(win, monkeypatch, layer_id, **choices):
    import dynamix.shell.main_window as mw

    base = {"name": "derived", "bands": [0], "vectors": False, "nest": False,
            "temporary": True}
    monkeypatch.setattr(mw, "ForkDialog", _Fork({**base, **choices}))
    before = set(win.project.sources)
    win._on_fork_derivative(layer_id)
    (new,) = set(win.project.sources) - before
    return win.project.sources[new]


def test_a_forked_residual_is_a_raw_dataset_that_tools_run_on(plain_window, qtbot,
                                                               monkeypatch):
    """Group "1", Show = residual, forked: a new dataset holding the data minus C1. Changing the
    parent afterwards does not touch it (no link back), and a tool dropped on it spawns a child
    that analyses the derivative's own pixels."""
    from dynamix.core.rasterfield import RasterField

    win = plain_window
    child = _whole_field_child(win, qtbot, "ssa2d")
    i = win._names.index("ssa2d")
    win._on_param_changed(i, "show", "residual")
    win._on_param_changed(i, "group", "1")
    expected = np.array(win._active_result["raster_out"])
    source = _fork(win, monkeypatch, child.layer_id, name="plain · minus C1")
    assert _Fork.offered["raster_labels"][0].startswith("as shown (data − [1]")
    assert source.temporary and source.label == "plain · minus C1"
    master = win.layer
    assert master.source_id == source.source_id and master.parent_id is None
    np.testing.assert_array_equal(win.field.values, expected)
    assert win.layer_list.layer_text(master.layer_id) == "plain · minus C1"
    assert win.layer_list._source_headers[source.source_id].parent() is None
    prov = RasterField.from_file(source.path).provenance
    assert prov["derived"]["from_layer"] == child.name
    assert {"device": "ssa2d"}.items() <= prov["derived"]["chain"][0].items()
    assert prov["derived"]["chain"][0]["params"]["group"] == "1"
    # no link back: the parent moves, the derivative does not
    win.layer_list.select_layer(child.layer_id)
    win._on_param_changed(win._names.index("ssa2d"), "group", "2")
    np.testing.assert_array_equal(RasterField.from_file(source.path).values, expected)
    # a tool on the derivative spawns a child over the derivative's pixels
    win.layer_list.select_layer(master.layer_id)
    assert win._is_raw_raster_dataset()
    spawned = _roi_child(win, qtbot, "cdf_edges")
    assert spawned.parent_id == master.layer_id and spawned.source_id == source.source_id
    np.testing.assert_array_equal(win._fields[spawned.layer_id].values, expected)


@pytest.mark.parametrize("fixture,roi", [("plain_window", (4, 5, 16, 20)),
                                         ("real_pic_window", (20, 24, 16, 20))])
def test_a_fork_of_an_roi_result_is_drawn_where_its_georeference_puts_it(fixture, roi, request,
                                                                         qtbot, monkeypatch):
    """The Raster tab places a fork by its OWN axes on the grid of the dataset it came from, so
    a correctly georeferenced fork lands exactly on its region."""
    win = request.getfixturevalue(fixture)
    r, c, h, w = roi
    _save(win, row=r, col=c, h=h, w=w)
    child = _roi_child(win, qtbot, "holder_measure")
    _fork(win, monkeypatch, child.layer_id)
    rect = win.canvas.image_item.mapRectToView(win.canvas.image_item.boundingRect())
    assert (rect.left(), rect.top()) == pytest.approx((c - 0.5, r - 0.5))
    assert (rect.width(), rect.height()) == pytest.approx((w, h))
    assert win.canvas._base_off == (r, c)
    # what is drawn in the fork's own file pixels moves with it
    win.canvas.set_saved_rois([{"label": "B", "row": 0, "col": 0, "h": 2, "w": 2,
                                "active": False}])
    xs, ys = win.canvas.saved_roi_item.getData()
    assert np.nanmin(xs) == pytest.approx(c - 0.5) and np.nanmin(ys) == pytest.approx(r - 0.5)


def test_a_fork_of_a_whole_field_result_sits_on_its_dataset(plain_window, qtbot, monkeypatch):
    win = plain_window
    child = _whole_field_child(win, qtbot, "holder_measure")
    _fork(win, monkeypatch, child.layer_id)
    assert win.canvas._base_off == (0, 0)


def test_forked_vectors_sit_nested_inside_their_dataset_and_keep_their_extrema(
        plain_window, qtbot, monkeypatch):
    win = plain_window
    dataset = win.project.layers[0].source_id
    child = _whole_field_child(win, qtbot, "cdf_edges")
    shown = sum(len(e["x"]) for e in win._active_result["extrema"])
    assert shown > 0
    source = _fork(win, monkeypatch, child.layer_id, bands=[], vectors=True, nest=True)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    assert win._names == ["derived_vectors"]
    assert win._is_raw_raster_dataset()                  # the loader is the dataset, not a tool
    assert sum(len(e["x"]) for e in win._active_result["extrema"]) == shown
    assert np.isnan(win.field.values).all()
    header = win.layer_list._source_headers[source.source_id]
    assert header.parent() is win.layer_list._source_headers[dataset]


def test_a_permanent_derivative_goes_where_save_as_says(plain_window, qtbot, monkeypatch,
                                                         tmp_path):
    from PySide6 import QtWidgets

    win = plain_window
    child = _whole_field_child(win, qtbot, "cdf_edges")
    target = tmp_path / "kept.npz"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))
    source = _fork(win, monkeypatch, child.layer_id, bands=[0], temporary=False)
    assert source.path == str(target) and target.exists() and not source.temporary
    assert source.sha256


def test_a_fork_refuses_a_result_that_is_not_on_screen(plain_window, qtbot, monkeypatch):
    win = plain_window
    notes = []
    win._notify = lambda msg, *a, **k: notes.append(msg)
    child = _whole_field_child(win, qtbot, "cdf_edges")
    win._pending_layers.add(child.layer_id)
    n = len(win.project.sources)
    win._on_fork_derivative(child.layer_id)
    assert len(win.project.sources) == n and any("fork" in m for m in notes)


def test_saving_a_project_leaves_temporary_derivatives_out_until_saved_as(
        plain_window, qtbot, monkeypatch, tmp_path):
    import json

    from PySide6 import QtWidgets

    win = plain_window
    notes = []
    win._notify = lambda msg, *a, **k: notes.append(msg)
    child = _whole_field_child(win, qtbot, "cdf_edges")
    source = _fork(win, monkeypatch, child.layer_id, name="scratch look")
    written = win._save_project_to(tmp_path / "p.dynamix")
    saved = json.loads(written.read_text(encoding="utf-8")) if written.suffix != ".zip" else None
    if saved is not None:
        assert source.source_id not in {s["source_id"] for s in saved["sources"]}
    assert any("scratch look" in m and "temporary" in m for m in notes)
    target = tmp_path / "kept.npz"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(target), "")))
    win._on_save_derivative(source.source_id)
    assert not source.temporary and source.path == str(target) and target.exists()


def test_the_components_window_forks_what_the_decomposition_shows(plain_window, qtbot):
    win = plain_window
    child = _whole_field_child(win, qtbot, "ssa2d")
    win._components_button.click()
    asked = []
    win._on_fork_derivative = asked.append
    win._components_window._fork_button.click()
    assert asked == [child.layer_id]


def test_a_derivative_keeps_its_parents_georeference_but_not_its_file_layout(
        plain_window, qtbot, monkeypatch):
    """The globe, the metre units and point back-projection read ``provenance["crs"]``: a fork
    carries the CRS over (with the grid's own axes). It never carries the PARENT file's layout
    keys (``source``/``window``/``full_dims``) -- those would send a native read to the parent's
    pixels instead of the derivative's."""
    from dynamix.core.rasterfield import RasterField
    from dynamix.geo.mapping import has_georeference

    win = plain_window
    prov = win._fields[win.project.layers[0].layer_id].provenance
    prov.update({"crs": "EPSG:32615", "source": "/nonexistent/plain.tif",
                 "window": {"row_off": 0, "col_off": 0}, "full_dims": (40, 50)})
    child = _whole_field_child(win, qtbot, "cdf_edges")
    source = _fork(win, monkeypatch, child.layer_id)
    back = RasterField.from_file(source.path)
    assert back.provenance["crs"] == "EPSG:32615" and has_georeference(win.field)
    assert not {"source", "window", "full_dims"} & set(back.provenance)
    parent = win._fields[child.layer_id] if child.layer_id in win._fields else None
    np.testing.assert_array_equal(back.x_axis, np.arange(50.0))
    assert parent is None or np.array_equal(back.y_axis, np.asarray(parent.y_axis))


# ------------------------------------------- The Band dialog's live preview

@pytest.mark.parametrize("where", ["whole", "roi"])
@pytest.mark.parametrize("mode", ["mask", "reconstruction"])
@pytest.mark.parametrize("tool", ["holder_measure", "holder_multiaffine"])
def test_the_live_band_preview_draws_on_whole_and_roi_results(plain_window, qtbot, where, mode,
                                                              tool):
    """Dragging the h band with Live on redraws the canvas. On an ROI result (selecting an ROI
    row sends the next tool to it) the h-map is the ROI's, so the preview must reconstruct the
    ROI's own values and draw on the ROI's own axes -- comparing it with the WHOLE field made
    the preview skip silently."""
    win = plain_window
    if where == "roi":
        _save(win)
        _roi_child(win, qtbot, tool)
    else:
        _whole_field_child(win, qtbot, tool)
    result = win._active_result
    h = np.asarray(result["h_map"])
    win._on_band_preview_requested(float(np.nanmin(h)), float(np.nanmax(h)) + 1.0, mode)
    shown = win.canvas._field
    assert ("·mask[" if mode == "mask" else "·band[") in shown.name
    assert shown.values.shape == h.shape                     # small fields: stride 1
    x_axis = result["_roi_axes"][0] if where == "roi" else win.field.x_axis
    np.testing.assert_array_equal(shown.x_axis, np.asarray(x_axis))


@pytest.mark.parametrize("tool", ["holder_measure", "holder_multiaffine"])
def test_reconstruct_commits_a_band_recon_child_on_an_roi_result(plain_window, qtbot, tool):
    """The Band dialog's Reconstruct on an ROI result: a band_recon child over the same ROI,
    its reconstruction the ROI's size."""
    win = plain_window
    _save(win)
    parent = _roi_child(win, qtbot, tool)
    h = np.asarray(win._active_result["h_map"])
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win._on_band_reconstruct_requested(float(np.nanmin(h)), float(np.nanmax(h)) + 1.0)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    child = win.layer
    assert child.parent_id == parent.layer_id
    assert child.tags.get("roi.window") == parent.tags.get("roi.window")
    assert np.asarray(win._active_result["raster_out"]).shape == h.shape
    assert [s.device for s in child.chain.steps] == [f"band_recon_{tool[len('holder_'):]}"]


def _append(win, qtbot, device):
    from dynamix.model.device import defaults_for, get_device

    desc = [{"device": n, "params": dict(p)} for n, p in zip(win._names, win._params)]
    desc.append({"device": device, "params": defaults_for(get_device(device))})
    win.strips.set_steps(desc, field=win.field)
    win._on_chain_edited(desc)
    qtbot.wait(30)                                    # a fork spawns one tick later


def test_a_decomposition_dropped_on_an_analyzed_layer_forks_a_sibling(plain_window, qtbot):
    win = plain_window
    win._start_worker = lambda: None
    master = win.layer
    _drop(win, qtbot, "wtmm2d")
    child = win.layer
    assert child.parent_id == master.layer_id
    _append(win, qtbot, "ssa2d")
    sibling = win.layer
    assert sibling is not child and sibling.parent_id == child.layer_id
    assert [s.device for s in sibling.chain.steps] == ["ssa2d"]
    assert [s.device for s in child.chain.steps] == ["wtmm2d"]       # the parent is untouched
    assert sibling.name == f"{child.name} · ssa2d"


def test_a_decomposition_dropped_on_an_roi_child_replaces_its_analyzer_in_place(plain_window,
                                                                               qtbot):
    win = plain_window
    win._start_worker = lambda: None
    win._on_roi_save({"roi_row": 4, "roi_col": 5, "roi_h": 16, "roi_w": 20,
                      "boundary": "auto"})
    _drop(win, qtbot, "wtmm2d")
    child = win.layer
    assert child.tags.get("roi.window") == "4,5,16,20"
    _append(win, qtbot, "ssa2d")
    assert win.layer is child
    assert [s.device for s in child.chain.steps] == ["ssa2d"]


def _band_reference(device, field, **band):
    """``device``'s (a band_recon variant's) reconstruction of ``field`` at ``band``."""
    from dynamix.model.device import get_device, validate_params

    recon = get_device(device)
    return recon.compute(field, validate_params(recon, band))["raster_out"]


@pytest.mark.parametrize("tool", ["holder_measure", "holder_multiaffine"])
def test_reconstruct_on_a_whole_field_mfa_layer_shows_its_band_row(plain_window, qtbot,
                                                                   monkeypatch, tool):
    """On a whole-field layer whose analysis is a Microcanonical MFA tool, Reconstruct writes
    the band into that step and shows its band row: no layer is added, and the h-map is not
    recomputed."""
    import dynamix.devices.holder_methods as hm

    win = plain_window
    parent = _whole_field_child(win, qtbot, tool)
    layers = len(win.project.layers)
    h = np.asarray(win._active_result["h_map"])
    lo, hi = float(np.nanmin(h)), float(np.nanmax(h)) + 1.0
    computed = []
    real = hm.method_arrays
    monkeypatch.setattr(hm, "method_arrays",
                        lambda *a, **k: computed.append(1) or real(*a, **k))
    win._on_band_reconstruct_requested(lo, hi, 2)
    qtbot.waitUntil(lambda: not win.is_computing
                    and (win._active_result or {}).get("raster_out") is not None,
                    timeout=60000)
    assert computed == []                          # the h-map stayed cached
    monkeypatch.undo()
    want = _band_reference(f"band_recon_{tool[len('holder_'):]}",
                           win._fields[parent.layer_id], h_lo=lo, h_hi=hi, min_island=2)
    np.testing.assert_array_equal(win._active_result["raster_out"], want)
    assert win.layer is parent and len(win.project.layers) == layers
    step = next(s for s in parent.chain.steps if s.device == tool)
    assert (step.params["h_lo"], step.params["h_hi"], step.params["min_island"],
            step.params["show"]) == (lo, hi, 2, "band")
    assert not win.layer_list._output_rows[parent.layer_id]["band"].hide_button.isChecked()


def test_reconstruct_on_a_locked_mfa_layer_is_refused(plain_window, qtbot):
    win = plain_window
    parent = _whole_field_child(win, qtbot, "holder_measure")
    warnings = []
    win.strips._show_warning = warnings.append
    win._on_lock_toggled(parent.layer_id, True)
    before = dict(parent.chain.steps[0].params)
    win._on_band_reconstruct_requested(-0.5, 0.25)
    assert warnings and parent.chain.steps[0].params == before
    assert win.layer is parent


def test_reconstruct_on_a_whole_field_holder_map_layer_adds_a_band_recon_child(plain_window,
                                                                               qtbot):
    win = plain_window
    parent = _whole_field_child(win, qtbot, "holder_map")
    h = np.asarray(win._active_result["h_map"])
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win._on_band_reconstruct_requested(float(np.nanmin(h)), float(np.nanmax(h)) + 1.0)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    child = win.layer
    assert child.parent_id == parent.layer_id
    assert [s.device for s in child.chain.steps] == ["band_recon"]


def test_the_band_dialog_opens_on_the_band_an_mfa_step_shows(plain_window, qtbot, monkeypatch):
    import dynamix.shell.main_window as mw

    got = []

    class _Signal:
        def connect(self, slot):
            pass

    class _Dialog:
        def __init__(self, h_values, *, h_lo=None, h_hi=None, parent=None):
            got.append((h_lo, h_hi))
            self.reconstructRequested = self.bandPreviewRequested = _Signal()

        def show(self):
            pass

        raise_ = activateWindow = show

    monkeypatch.setattr(mw, "BandDialog", _Dialog)
    win = plain_window
    layer = _whole_field_child(win, qtbot, "holder_measure")
    win._on_band_dialog_requested()                # Show on the h-map: nothing to seed
    win._on_recon_knob_changed("h_lo", -0.5)
    win._on_recon_knob_changed("h_hi", 0.25)
    win._on_band_dialog_requested()                # still the h-map on show
    win.layer_list.outputHideToggled.emit(layer.layer_id, "band_mask", False)
    qtbot.waitUntil(lambda: not win.is_computing and win._out_request is None, timeout=60000)
    win._on_band_dialog_requested()
    assert got == [(None, None), (None, None), (-0.5, 0.25)]


def test_reconstruct_on_a_band_row_of_a_stack_shows_that_rows_band(qtbot, registered_builtins):
    """A stack's band row runs holder_measure on its own band (band_select first); Reconstruct
    shows that band's reconstruction on the row itself."""
    from dynamix.model.device import defaults_for, get_device
    from dynamix.shell.main_window import MainWindow

    rng = np.random.default_rng(4)
    v = np.stack([rng.standard_normal((40, 50)).cumsum(0) for _ in range(2)], axis=-1)
    stack = RasterField(name="stack", values=v, frame=LocalFrame(), x_axis=np.arange(50.0),
                        y_axis=np.arange(40.0))
    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win.load_field(stack, "/nonexistent/stack.npz")
    master = win.layer
    row = next(l for l in win.project.layers
               if l.parent_id == master.layer_id and l.tags.get("band.id") == "#1")
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win.layer_list.select_layer(row.layer_id)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    desc = [{"device": "band_select", "params": dict(row.chain.steps[0].params)},
            {"device": "holder_measure", "params": defaults_for(get_device("holder_measure"))}]
    with qtbot.waitSignal(win.resolved, timeout=60000):
        win.strips.set_steps(desc, field=win.field)
        win._on_chain_edited(desc)
    qtbot.waitUntil(lambda: not win.is_computing, timeout=60000)
    assert win.layer is row
    layers = len(win.project.layers)
    h = np.asarray(win._active_result["h_map"])
    lo, hi = float(np.nanmin(h)), float(np.nanmax(h)) + 1.0
    win._on_band_reconstruct_requested(lo, hi)
    plane = RasterField(name="b", values=v[..., 1], frame=LocalFrame(), x_axis=np.arange(50.0),
                        y_axis=np.arange(40.0))
    want = _band_reference("band_recon_measure", plane, h_lo=lo, h_hi=hi)
    qtbot.waitUntil(lambda: not win.is_computing
                    and (win._active_result or {}).get("raster_out") is not None,
                    timeout=60000)
    np.testing.assert_array_equal(win._active_result["raster_out"], want)
    assert win.layer is row and len(win.project.layers) == layers
    assert [s.device for s in row.chain.steps] == ["band_select", "holder_measure"]


@pytest.mark.parametrize("where", ["whole", "roi"])
@pytest.mark.parametrize("mode", ["mask", "reconstruction"])
def test_a_strided_live_band_preview_is_registered_over_its_whole_extent(plain_window, qtbot,
                                                                         monkeypatch, where, mode):
    """A live preview decimated by a stride s (a field or ROI over the preview budget) covers the
    SAME file pixels as the full-resolution raster: the derived field is stamped as a strided
    picture (display_stride, full_dims, display_anchor "sample"), so the canvas pins its rect to
    the native extent. Without the stamps the canvas treats the preview as a full-resolution
    raster s times smaller and draws it in the top-left corner of the ROI."""
    import dynamix.shell.main_window as mw
    from dynamix.roi.picture import display_stride

    win = plain_window
    if where == "roi":
        _save(win)                                        # 16 x 20 at (row 4, col 5)
        _roi_child(win, qtbot, "holder_measure")
        row_off, col_off, h, w = 4, 5, 16, 20
    else:
        _whole_field_child(win, qtbot, "holder_measure")
        row_off, col_off, h, w = 0, 0, 40, 50
    monkeypatch.setattr(mw, "_PREVIEW_MAX_DIM", 8)
    s = -(-max(h, w) // 8)
    assert s > 1
    hm = np.asarray(win._active_result["h_map"])
    win._on_band_preview_requested(float(np.nanmin(hm)), float(np.nanmax(hm)) + 1.0, mode)
    shown = win.canvas._field
    assert shown.values.shape == (-(-h // s), -(-w // s))
    assert display_stride(shown) == s
    item = win.canvas.image_item
    r = item.mapRectToView(item.boundingRect())
    assert (r.x(), r.y()) == (col_off - s / 2, row_off - s / 2)
    assert abs(r.width() - w) < s and abs(r.height() - h) < s


def test_an_roi_forks_its_own_pixels_as_a_dataset(plain_window, qtbot, monkeypatch):
    """"Fork ROI as dataset…" on the ROI row: the region's pixels, read off the source, become a
    dataset of their own with the ROI recorded as history; the parent is untouched."""
    import dynamix.shell.main_window as mw

    win = plain_window
    parent = np.asarray(win.field.values)
    _save(win, row=4, col=5, h=16, w=20)
    roi = win.project.rois[-1]
    monkeypatch.setattr(mw, "ForkDialog", _Fork({"name": "roi crop", "bands": [0], "vectors": False,
                                                 "nest": True, "temporary": True}))
    before = set(win.project.sources)
    win._on_fork_roi_requested(roi.roi_id)
    (new,) = set(win.project.sources) - before
    forked = win._field_for_source(new)
    np.testing.assert_array_equal(np.asarray(forked.values), parent[4:20, 5:25])
    assert forked.provenance["derived"]["roi"] == {"row": 4, "col": 5, "h": 16, "w": 20, "label": roi.label}
    assert win.project.sources[new].nest_under == roi.source_id
    np.testing.assert_array_equal(np.asarray(win._field_for_source(roi.source_id).values), parent)


def test_what_stands_in_a_forks_place_is_drawn_at_the_forks_place(plain_window, qtbot, monkeypatch):
    """A fork is drawn where its region was on its source. A field stage's live picture while a knob
    moves and a tool's result raster stand in the fork's place, so they are pinned there too, where
    both were drawn from the source's first pixel."""
    import dynamix.shell.main_window as mw

    def rect():
        r = win.canvas.image_item.mapRectToView(win.canvas.image_item.boundingRect())
        return (r.x(), r.y(), r.width(), r.height())

    win = plain_window
    _save(win, row=4, col=5, h=16, w=20)
    monkeypatch.setattr(mw, "ForkDialog", _Fork({"name": "roi crop", "bands": [0], "vectors": False,
                                                 "nest": True, "temporary": True}))
    win._on_fork_roi_requested(win.project.rois[-1].roi_id)
    place = (4.5, 3.5, 20.0, 16.0)                              # (col - 1/2, row - 1/2, w, h)
    assert rect() == place
    win.add_device("binarize")
    qtbot.waitUntil(lambda: win._thread is None, timeout=10000)
    step = win._names.index("binarize")
    win._on_param_changed(step, "divide_from", "slider")
    qtbot.waitUntil(lambda: win._thread is None, timeout=10000)
    win._on_param_changed(step, "divide", float(np.median(win.field.values)))
    assert win._holder_raster_ref is None and rect() == place   # the live picture, ahead of the run
    qtbot.waitUntil(lambda: win._thread is None, timeout=10000)
    assert rect() == place                                      # the field the stage made
    shown = win._holder_raster_ref                              # the stage's field, still up
    win.add_device("holder_measure")
    qtbot.waitUntil(lambda: win._thread is None and win._holder_raster_ref is not None
                    and win._holder_raster_ref is not shown, timeout=30000)
    assert rect() == place                                      # a result's raster


def test_a_refined_field_at_an_roi_draws_over_the_rois_file_pixels(plain_window, qtbot):
    """Dyadic interpolation at the 16 x 20 ROI makes a 31 x 39 field half a file pixel apart; the
    canvas draws it over the ROI's own 16 x 20 file pixels, so the ROI's outline encloses it."""
    win = plain_window
    _save(win)                                                  # (4, 5, 16, 20), active
    _roi_child(win, qtbot, "dyadic_interpolation")
    assert win.layer.tags.get("roi.window") == "4,5,16,20"      # the drop ran on the ROI
    assert win._active_field[1].values.shape == (31, 39)
    rect = win.canvas.image_item.mapRectToView(win.canvas.image_item.boundingRect())
    assert (rect.x(), rect.y()) == (4.75, 3.75)                 # (col - 1/4, row - 1/4)
    assert (rect.width(), rect.height()) == (19.5, 15.5)        # 39 and 31 samples at 1/2


def test_a_refined_fork_sits_where_its_region_was_at_half_a_pixel_per_sample(plain_window):
    """A fork of the dyadic refinement of ROI (4, 5, 16, 20) carries axes half a pixel apart from
    (4, 5): its origin on the source's grid is (4, 5) and its pitch 1/2, not "off the grid"."""
    win = plain_window
    fork = RasterField(name="refined", values=np.zeros((31, 39)), frame=LocalFrame(),
                       x_axis=5 + 0.5 * np.arange(39.0), y_axis=4 + 0.5 * np.arange(31.0))
    fork.provenance["derived"] = {"from_dataset": "/nonexistent/plain.npz"}
    assert win._display_origin(fork) == (4, 5)
    assert win._display_pitch(fork) == (0.5, 0.5)


@pytest.mark.parametrize("pitch, size", [(4.0, (6, 8)), (0.5, (31, 39))])
def test_a_field_stages_result_on_a_pitched_fork_lands_where_the_fork_is_drawn(plain_window, qtbot,
                                                                              pitch, size):
    """A fork coarser or finer than its source draws each sample over its pitch of the source's
    pixels; a field stage's result on it lands on the same pixels as the fork itself."""
    win = plain_window
    ny, nx = size
    fork = RasterField(name="pitched", values=np.random.default_rng(1).standard_normal((ny, nx)),
                       frame=LocalFrame(), x_axis=5 + pitch * np.arange(float(nx)),
                       y_axis=4 + pitch * np.arange(float(ny)))
    fork.provenance["derived"] = {"from_dataset": "/nonexistent/plain.npz"}
    win.load_field(fork, "/nonexistent/pitched.npz")

    def rect():
        r = win.canvas.image_item.mapRectToView(win.canvas.image_item.boundingRect())
        return (r.x(), r.y(), r.width(), r.height())

    dataset = rect()
    assert dataset[2:] == (nx * pitch, ny * pitch)
    win.add_device("binarize")
    qtbot.waitUntil(lambda: win._thread is None and win._active_field is not None, timeout=30000)
    assert win._active_field[1] is not win.field and rect() == pytest.approx(dataset)


def test_dd_workflow_reading_uses_native_roi_shape_without_reading_pixels(qtbot, registered_builtins):
    from dynamix.devices.interpolation import DyadicInterpolation
    from dynamix.model.chain import Chain
    from dynamix.model.layer import Layer
    from dynamix.shell.main_window import _workflow_reading_field
    from dynamix.shell.workflow_zone import WorkflowZone

    field = _picture(full=(4096, 4096), s=8)
    layer = Layer(layer_id=1, name="ROI", source_id="s", chain=Chain(()),
                  tags={"roi.window": "20,30,512,512"})
    view = _workflow_reading_field(layer, field)
    assert view.values is field.values
    assert "_reading_shape" not in field.provenance
    zone = WorkflowZone()
    qtbot.addWidget(zone)
    zone.set_steps([{"device": "dyadic_interpolation", "params": {"levels": 1}}], field=view)
    box = zone._boxes[0]
    assert box._derived_labels["levels"].text().startswith("1023 × 1023")
    box._on_control_changed("levels", 2)
    assert box._derived_labels["levels"].text().startswith("2045 × 2045")
    box._on_control_changed("levels", 1)
    box._on_control_changed("edge", "periodic")
    assert box._derived_labels["levels"].text().startswith("1023 × 1023")


def test_whole_field_interpolation_displays_its_product_with_source_hidden(plain_window, qtbot):
    win = plain_window
    win._on_source_hide_toggled(win.layer.source_id, True)
    child = _whole_field_child(win, qtbot, 'dyadic_interpolation')
    assert 'roi.window' not in child.tags
    assert win._active_field[1].values.shape == (79, 99)
    assert win.canvas.image_item.isVisible()


def test_armed_roi_resizes_and_repositions_despite_an_invalid_old_origin(plain_window):
    win = plain_window
    win.roi_panel.show_roi(0, 0, 16, 20, (None, 'px'), dims=(40, 50))
    win.roi_panel.place_button.click()
    win.roi_panel.edit('roi_row').setText('39')
    win.roi_panel.edit('roi_col').setText('49')
    win.roi_panel.edit('roi_h').setText('24')
    win.roi_panel.edit('roi_w').setText('30')
    assert win.canvas._roi_place == (24, 30)
    win.canvas.roiPlaced.emit(8, 10, 24, 30)
    spec = win.roi_panel.values()
    assert (spec['roi_row'], spec['roi_col'], spec['roi_h'], spec['roi_w']) == (8, 10, 24, 30)


def test_closing_the_roi_panel_gives_the_docks_their_heights_back(pic_window, qtbot):
    """The panel raises the Processing dock's minimum height, which the dock layout takes from the
    docks around it (the tool list above, the chain below); its × returns what it took."""
    win = pic_window
    win.resize(1500, 1200)
    win.show()
    qtbot.wait(100)
    before = {name: dock.height() for name, dock in win.docks.items()}
    win._on_roi_tool_clicked()
    qtbot.wait(100)
    assert win.docks["dock.browser"].height() < before["dock.browser"]
    win.roi_panel.close_button.click()
    qtbot.wait(100)
    assert {name: dock.height() for name, dock in win.docks.items()} == before
    win._on_roi_tool_clicked()                              # and so at every later close
    qtbot.wait(100)
    win._reset_roi_selection()                              # a layer switch closes it too
    qtbot.wait(100)
    assert {name: dock.height() for name, dock in win.docks.items()} == before
