# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Child datasets pin IN PLACE.

The session canvas's data space becomes FILE-ABSOLUTE: a field carrying a window offset
(``provenance["window"]``) draws at that offset — image, extrema overlay, bands, ghosts —
and every input gesture (ROI drag, place-box, picks, transects) converts back through the
same base. A whole-file field has offset (0, 0) and nothing changes; a wtmm2d_roi overlay
on a windowed parent lands exactly where it always did (display_offset + base compose to
the file-absolute position).
"""
from __future__ import annotations

import numpy as np
import pytest

from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.shell.canvas import Canvas


def _child_field(n=16, row_off=5, col_off=7):
    f = RasterField(name="child", values=np.zeros((n, n)), frame=LocalFrame(),
                    x_axis=np.arange(n, dtype=np.float64),
                    y_axis=np.arange(n, dtype=np.float64))
    f.provenance["window"] = {"row_off": row_off, "col_off": col_off}
    return f


def _result(n=16):
    ext = {"x": np.array([3], dtype=np.int64), "y": np.array([2], dtype=np.int64),
           "mod": np.ones(1), "arg": np.zeros(1),
           "line_id": np.array([-1], dtype=np.int64)}
    return {"extrema": [ext], "chains": [], "_shape": (n, n), "scales": np.array([1.0])}


def test_windowed_field_draws_at_its_file_position(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_child_field())
    rect = canvas.image_item.mapRectToView(canvas.image_item.boundingRect())
    assert (rect.x(), rect.y()) == (6.5, 4.5)          # (col_off-0.5, row_off-0.5)
    assert (rect.width(), rect.height()) == (16.0, 16.0)


def test_result_overlays_ride_at_the_same_offset(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_child_field())
    canvas.set_result(_result(), 0)
    rect = canvas.extrema_raster_item.mapRectToView(
        canvas.extrema_raster_item.boundingRect())
    assert (rect.x(), rect.y()) == (6.5, 4.5)
    # the orphan dot at field-local (3, 2) lights file-absolute pixel (7+3, 5+2) -- on the
    # isolated-maxima raster, which rides at the same offset
    rect = canvas.isolated_raster_item.mapRectToView(canvas.isolated_raster_item.boundingRect())
    assert (rect.x(), rect.y()) == (6.5, 4.5)
    rgba = np.asarray(canvas.isolated_raster_item.image).transpose(1, 0, 2)
    assert set(zip(*np.nonzero(rgba[..., 3]))) == {(2, 3)}   # local inside the overlay image


def test_whole_file_fields_are_unchanged(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(np.zeros((16, 16), dtype=np.float32))
    rect = canvas.image_item.mapRectToView(canvas.image_item.boundingRect())
    assert (rect.x(), rect.y()) == (-0.5, -0.5)


def test_roi_band_and_place_origin_convert_through_the_base(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_child_field())
    # numeric-edit band: local pixels [row=2, col=3, 4x5] must DRAW at file-absolute cells
    canvas.show_roi_band(2, 3, 4, 5)
    xs, ys = canvas.roi_band_item.getData()
    assert (xs.min(), xs.max()) == (3 + 7 - 0.5, 3 + 5 + 7 - 0.5)
    assert (ys.min(), ys.max()) == (2 + 5 - 0.5, 2 + 4 + 5 - 0.5)
    # place-box origin: a click at file-absolute (12, 8) is field-local (5, 3);
    # a 3x3 box centred there starts at local (row=2, col=4)
    assert canvas._roi_place_origin((12.0, 8.0), 3, 3) == (2, 4)


def test_set_colormap_resolves_matplotlib_ramps(qtbot):
    """The ramp combo lists EVERY matplotlib colormap, but pg.ImageItem.setColorMap(str)
    resolves only pyqtgraph's few local maps -- everything else raises. set_colormap falls
    back to source='matplotlib', so 'terrain'/'RdBu'/'gray' actually apply."""
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(np.zeros((8, 8), dtype=np.float32))
    canvas.set_colormap("terrain")
    assert canvas._colormap == "terrain"
    import pyqtgraph as pg
    expected = pg.colormap.get("terrain", source="matplotlib").getLookupTable(nPts=32)
    got = canvas.image_item.getColorMap().getLookupTable(nPts=32)
    assert np.array_equal(got, expected)
    canvas.set_colormap("no-such-map-xyz")          # unknown stays tolerant, keeps terrain
    assert canvas._colormap == "terrain"


# ------------------------------------------------ The display picture

def _picture(ny=10, nx=14, s=5, full=(50, 70)):
    f = RasterField(name="pic", values=np.arange(ny * nx, dtype=float).reshape(ny, nx),
                    frame=LocalFrame(), x_axis=np.arange(nx, dtype=np.float64),
                    y_axis=np.arange(ny, dtype=np.float64))
    f.provenance.update({"display_stride": s, "full_dims": full,
                         "window": {"row_off": 0, "col_off": 0}})
    return f


def _rect(canvas):
    r = canvas.image_item.mapRectToView(canvas.image_item.boundingRect())
    return r.x(), r.y(), r.width(), r.height()


def test_picture_samples_are_drawn_over_their_native_blocks(qtbot):
    """Sample k covers FILE pixels [k*s, (k+1)*s): the image spans the native extent, so a
    box, an ROI child and a result all sit on the file pixels the user drew over."""
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_picture())
    assert _rect(canvas) == (-0.5, -0.5, 70.0, 50.0)
    assert canvas._field_shape() == (50, 70)


def test_a_partial_last_block_keeps_exact_blocks_and_gestures_clamp_to_the_file(qtbot):
    """A file whose dims are not a multiple of the stride: every sample still covers exactly
    s pixels (the rect overhangs the file by < s), while gestures clamp to the FILE."""
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_picture(full=(48, 69)))
    assert _rect(canvas) == (-0.5, -0.5, 70.0, 50.0)
    assert canvas._field_shape() == (48, 69)
    assert canvas._roi_place_origin((68.0, 47.0), 10, 10) == (38, 59)


def test_canvas_lod_decimation_has_no_far_edge_drift(qtbot):
    """The canvas's own display decimation (lod_stride): ceil(n/s) samples each cover exactly
    s pixels -- the rect is ceil(n/s)*s, never n (which squeezed every sample by up to one
    displayed sample at the far edge) -- and each block is centred on the pixel its sample was
    read from: sample k, read at pixel k*s, spans [k*s - s/2, k*s + s/2)."""
    f = RasterField(name="big", values=np.zeros((100, 100)), frame=LocalFrame(),
                    x_axis=np.arange(100.0), y_axis=np.arange(100.0))
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(f, max_dim=40)                      # lod stride 3 -> 34 samples
    assert _rect(canvas) == (-1.5, -1.5, 102.0, 102.0)
    assert canvas._field_shape() == (100, 100)


def test_a_strided_preview_and_the_decimated_picture_it_previews_are_pinned_alike(qtbot):
    """A live preview holds every s-th sample of a raster, stamped as centred on its samples; the
    settled raster is drawn through the canvas's own decimation at the same stride. Both show the
    same samples, so both are pinned to the same rectangle and nothing moves at the landing."""
    values = np.arange(100.0 * 100.0).reshape(100, 100)
    f = RasterField(name="big", values=values, frame=LocalFrame(),
                    x_axis=np.arange(100.0), y_axis=np.arange(100.0))
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(f, max_dim=40)
    settled = _rect(canvas)
    preview = RasterField(name="preview", values=values[::3, ::3], frame=LocalFrame(),
                          x_axis=np.arange(100.0)[::3], y_axis=np.arange(100.0)[::3])
    preview.provenance.update(display_stride=3, display_anchor="sample", full_dims=(100, 100))
    canvas.set_field(preview)
    assert _rect(canvas) == settled


def test_a_block_picture_decimated_by_the_canvas_keeps_its_blocks_centres(qtbot):
    """A display picture's sample stands for a block of file pixels from its first (4 px: its
    centre 1.5 px in). Drawn at every 2nd sample, a drawn block is 8 px about that centre."""
    f = RasterField(name="pic", values=np.zeros((50, 50)), frame=LocalFrame(),
                    x_axis=np.arange(50.0), y_axis=np.arange(50.0))
    f.provenance.update(display_stride=4, full_dims=(200, 200))
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(f)
    assert _rect(canvas) == (-0.5, -0.5, 200.0, 200.0)
    canvas.set_field(f, max_dim=25)                      # lod stride 2 -> 25 samples of 8 px
    assert _rect(canvas) == (-2.5, -2.5, 200.0, 200.0)


def test_saved_rois_are_outlined_at_their_file_pixels(qtbot):
    """Saved ROIs draw as outlines around the CELLS of their file pixels
    (centre registration: [c-0.5, c+w-0.5] x [r-0.5, r+h-0.5]), active one separately."""
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_picture())
    canvas.set_saved_rois([{"label": "A", "row": 10, "col": 20, "h": 8, "w": 6, "active": False},
                           {"label": "B", "row": 30, "col": 40, "h": 5, "w": 5, "active": True}])
    x, y = canvas.saved_roi_item.getData()
    fx = x[np.isfinite(x)]
    assert fx.min() == 19.5 and fx.max() == 25.5
    ax, ay = canvas.active_roi_item.getData()
    assert np.nanmin(ax) == 39.5 and np.nanmax(ay) == 34.5
    assert [t.toPlainText() for t in canvas._saved_roi_labels] == ["A", "B"]
    canvas.set_saved_rois([])
    x, _ = canvas.saved_roi_item.getData()
    assert x is None or len(x) == 0


def _refined_child(n=16, row_off=5, col_off=7):
    """One dyadic refinement of a 16 x 16 window at (5, 7): 31 samples per axis, half a file pixel
    apart, sample 0 on file pixel (5, 7)."""
    m = 2 * n - 1
    f = RasterField(name="refined", values=np.zeros((m, m)), frame=LocalFrame(),
                    x_axis=col_off + 0.5 * np.arange(m, dtype=np.float64),
                    y_axis=row_off + 0.5 * np.arange(m, dtype=np.float64))
    f.provenance["window"] = {"row_off": row_off, "col_off": col_off}
    return f


def test_a_refined_field_draws_over_its_file_pixels_not_its_sample_count(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_refined_child(), display_pitch=(0.5, 0.5))
    rect = canvas.image_item.mapRectToView(canvas.image_item.boundingRect())
    # sample 0 is centred on file pixel (5, 7); 31 samples half a pixel apart span 15.5 pixels
    assert (rect.x(), rect.y()) == (6.75, 4.75)
    assert (rect.width(), rect.height()) == (15.5, 15.5)
    # the saved ROI the field came from still outlines its own file cells, enclosing the image
    canvas.set_saved_rois([{"label": "A", "row": 5, "col": 7, "h": 16, "w": 16, "active": True}])
    xs, ys = (np.asarray(a, dtype=float) for a in canvas.active_roi_item.getData())
    assert (np.nanmin(xs), np.nanmax(xs), np.nanmin(ys), np.nanmax(ys)) == (6.5, 22.5, 4.5, 20.5)
    # the ROI gesture clamps to the field's extent in file pixels, not to 31
    assert canvas._field_shape() == (16, 16)


def test_a_result_on_a_refined_field_draws_at_the_field_pitch(qtbot):
    """An analysis of a refined child is in the child's sample grid; the canvas draws it through
    the same registration as the child's image (sample × pitch + the window offset), so a
    maximum at sample (3, 2) of a half-pitch child at (5, 7) lands on file (7 + 1.5, 5 + 1.0),
    the maxima raster covers the image's rect, and a click converts back to the sample."""
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_refined_child(), display_pitch=(0.5, 0.5))
    canvas.set_result(_result(n=31), 0)
    xs, ys = canvas.extrema_item.getData()
    assert (float(xs[0]), float(ys[0])) == (8.5, 6.0)
    rect = canvas.isolated_raster_item.mapRectToView(canvas.isolated_raster_item.boundingRect())
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == (6.75, 4.75, 15.5, 15.5)
    assert canvas.result_xy((8.5, 6.0)) == (3.0, 2.0)
    assert canvas.sample_xy((8.5, 6.0), _result(n=31)) == (3.0, 2.0)
    assert canvas.sample_xy((8.5, 6.0)) == (3.0, 2.0)               # the field's own samples, no result drawn
    region = {**_result(n=31), "_roi": {"roi": (9, 11, 8, 8)}}       # a result on a region 4 rows, 4 columns in
    assert canvas.sample_xy((8.5 + 2.0, 6.0 + 2.0), region) == (3.0, 2.0)
    # the ROI box of a region result on the child spans its samples at the pitch
    result = _result(n=31)
    result["_roi"] = {"roi": (2, 4, 6, 8)}
    canvas.set_result(result, 0)
    bx, by = canvas.roi_bounds_item.getData()
    # display_offset = roi − window = (−3, −3) samples → × ½ → file (5 − 1.5, 7 − 1.5); the box is 8 × ½ wide
    assert (min(bx), max(bx)) == (5.5 - 0.25, 5.5 - 0.25 + 4.0)
    assert (min(by), max(by)) == (3.5 - 0.25, 3.5 - 0.25 + 3.0)


def test_roi_geometry_on_a_refined_fork_is_in_the_forks_own_samples(qtbot):
    """A fork of a refined grid draws at pitch 1/4 over its parent's footprint; its ROI numbers
    index the fork's samples, so the clamp, the band, the place origin and the saved outline
    convert through that pitch."""
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(np.zeros((157, 197), dtype=np.float32), display_pitch=(0.25, 0.25),
                     roi_pitch=(0.25, 0.25))
    assert canvas._field_shape() == (157, 197)
    canvas.show_roi_band(80, 100, 64, 80)
    xs, ys = canvas.roi_band_item.getData()
    assert (xs.min(), xs.max()) == (0.25 * 99.5, 0.25 * 179.5)
    assert (ys.min(), ys.max()) == (0.25 * 79.5, 0.25 * 143.5)
    assert canvas._roi_place_origin((34.875, 27.875), 64, 80) == (80, 100)
    canvas.set_saved_rois([{"label": "A", "row": 80, "col": 100, "h": 64, "w": 80, "active": True}])
    xs, ys = canvas.active_roi_item.getData()
    assert (np.nanmin(xs), np.nanmax(xs)) == (0.25 * 99.5, 0.25 * 179.5)
    assert (np.nanmin(ys), np.nanmax(ys)) == (0.25 * 79.5, 0.25 * 143.5)


def test_a_produced_field_keeps_its_rois_in_the_datasets_pixels(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(np.zeros((157, 197), dtype=np.float32), display_pitch=(0.25, 0.25),
                     roi_pitch=(1.0, 1.0))
    assert canvas._field_shape() == (40, 50)
    canvas.show_roi_band(20, 25, 16, 20)
    xs, ys = canvas.roi_band_item.getData()
    assert (xs.min(), xs.max()) == (24.5, 44.5) and (ys.min(), ys.max()) == (19.5, 35.5)


@pytest.mark.parametrize("pitch", [(1.0, 1.0), (4.0, 4.0), (0.5, 0.5)])
def test_a_registered_raster_moves_by_its_offset_in_samples_at_the_fields_pitch(qtbot, pitch):
    """A raster whose samples register (dx, dy) samples off their index draws that far off, as
    its maxima do: at a pitch of p file pixels per sample, p times as many pixels."""
    import dataclasses

    canvas = Canvas()
    qtbot.addWidget(canvas)
    plain = RasterField(name="f", values=np.zeros((6, 8)), frame=LocalFrame(),
                        x_axis=np.arange(8.0), y_axis=np.arange(6.0))
    moved = dataclasses.replace(plain, provenance={"display_offset": (-0.5, -0.25)})
    corners = []
    for field in (plain, moved):
        canvas.set_field(field, display_pitch=pitch)
        rect = canvas.image_item.mapRectToView(canvas.image_item.boundingRect())
        corners.append((rect.x(), rect.y()))
    (x0, y0), (x1, y1) = corners
    assert (x1 - x0, y1 - y0) == pytest.approx((-0.5 * pitch[1], -0.25 * pitch[0]))
