# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Map draws the datasets of one sample together, each through its placement, with no map
CRS: the admission rule, the placed transform of rasters and of every overlay, the strip rows
left unpainted, the redraw signatures, the hit test, the readout of each dataset's own file pixel
and the display member's y direction and unit."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6 import QtCore

from dynamix.core import sample_frame as sf
from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.core.sample_frame import IDENTITY, Placement
from dynamix.geo.placement import Placed, image_rows, placed
from dynamix.model.layer_stack import Row
from dynamix.model.project import Project
from dynamix.shell.map_view import MapView, RowContent
from tests.test_map_view import STYLE, STYLE_EXT

UM = "µm"


def _image(name, ny, nx, step, *, y_down=True, unit=UM, strip=0, values=None):
    """An image read with its header's pixel size: axes at the pixel-centre indices times the
    step, the rows growing down the picture (``y_down``) or up it."""
    x = step * np.arange(nx, dtype=np.float64)
    rows = np.arange(ny, dtype=np.float64)
    y = step * rows if y_down else step * (ny - 1 - rows)
    v = np.arange(ny * nx, dtype=np.float64).reshape(ny, nx) if values is None else values
    f = RasterField(name=name, values=v, x_axis=x, y_axis=y,
                    frame=LocalFrame(x0=x[0], y0=y[0], dx=step, dy=step if y_down else -step,
                                     units=unit))
    f.provenance["full_dims"] = (ny, nx)
    if strip:
        f.provenance["image_strip_rows"] = strip
    return f


def _sample(*names, sample="OR90"):
    """Sources ``src0``, ``src1``, ... labelled ``names``, all in one sample."""
    p = Project()
    for n in names:
        p.add_source(f"/data/{n}.tif", label=n)
    s = p.add_sample(sample)
    for sid in p.sources:
        sf.set_sample(p, sid, s.sample_id)
    return p


def _link(p, member, anchor, matrix):
    sf.place(p, member, Placement(relative_to=anchor, family="affine", method="points",
                                  matrix=matrix))


def _rot_mirror(tx, ty, degrees=30.0, s1=1.3, s2=0.7):
    """R(degrees)·diag(s1, s2)·diag(1, -1): a rotation, unequal stretches and a mirror."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    lin = np.array([[c, -s], [s, c]]) @ np.diag([s1, s2]) @ np.diag([1.0, -1.0])
    return (lin[0, 0], lin[0, 1], tx, lin[1, 0], lin[1, 1], ty)


def _view(qtbot, crs=None):
    v = MapView()
    qtbot.addWidget(v)
    v.set_map_crs(crs)
    return v


def _show(v, p, fields, rows, extra=None):
    """Draw ``rows`` (``(row_id, kind)``, bottom first) of project ``p``: a ``src:<sid>`` row
    as its dataset's raster, any other from ``extra``, each with its dataset's placement."""
    extra = extra or {}

    def content(rid):
        if rid in extra:
            return extra[rid]
        sid = rid.split(":", 1)[1]
        return RowContent("raster", field=fields[sid], style=STYLE, place=placed(p, sid, fields))

    return v.show_stack([(Row(rid, kind), True, 1.0) for rid, kind in rows], content)


def _raster_rows(*sids):
    return [(f"src:{s}", "raster") for s in sids]


def _xy(point):
    return np.array([point.x(), point.y()])


def _assert_rel(got, want, rel):
    want = np.asarray(want, dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=rel, atol=rel * float(np.max(np.abs(want))))


# --------------------------------------------------------------------------- headless helpers


def test_placed_resolves_a_dataset_into_its_display_members_frame():
    p = _sample("zone", "zoom", "lone")
    zone, zoom = _image("zone", 40, 50, 0.79), _image("zoom", 30, 20, 0.15, y_down=False)
    lone = _image("lone", 8, 8, 0.1)
    _link(p, "src1", "src0", _rot_mirror(5.0, 7.0))
    fields = {"src0": zone, "src1": zoom, "src2": lone}
    got = placed(p, "src1", fields)
    assert isinstance(got, Placed)
    assert (got.group, got.label, got.sample, got.sample_name, got.dataset) == \
        ("src0", "zone", "smp0", "OR90", "zoom")
    assert got.matrix == sf.between(p, "src1", "src0")[0]
    assert got.frame is zone.frame and got.y_down is True          # the display member's
    assert got.stretch == pytest.approx(math.sqrt(1.3 * 0.7))
    root = placed(p, "src0", fields)
    assert root.matrix == IDENTITY and root.group == "src0"
    alone = placed(p, "src2", fields)                              # its own group, not the root's
    assert (alone.group, alone.label, alone.matrix) == ("src2", "lone", IDENTITY)
    q = Project()
    q.add_source("/data/x.tif")
    assert placed(q, "src0", {"src0": zone}) is None                # in no sample


def test_a_placement_set_aside_tops_its_own_group_and_says_why():
    p = _sample("zone", "zoom")
    _link(p, "src1", "src0", _rot_mirror(5.0, 7.0))
    p.sources["src1"].placement_aside = "the anchor's pixel size changed since placed"
    fields = {"src0": _image("zone", 40, 50, 0.79), "src1": _image("zoom", 30, 20, 0.15)}
    got = placed(p, "src1", fields)
    assert got.group == "src1" and got.aside == "the anchor's pixel size changed since placed"


def test_image_rows_leave_out_the_files_info_strip():
    whole = _image("cl", 30, 20, 0.5, strip=6)
    assert image_rows(whole) == 24
    assert image_rows(_image("plain", 30, 20, 0.5)) == 30
    # A window of the file: rows 10..19 lie above the strip, rows 20..27 straddle it.
    for row_off, height, want in ((10, 10, 10), (20, 8, 4), (26, 4, 0)):
        win = _image("w", height, 20, 0.5, strip=6)
        win.y_axis = 0.5 * (row_off + np.arange(height, dtype=np.float64))
        win.provenance.update({"window": {"row_off": row_off, "col_off": 0},
                               "full_dims": (30, 20)})
        assert image_rows(win) == want
    # A display picture: samples at block centres 3k + 1 of a 30-row file.
    pic = _image("pic", 10, 7, 0.5, strip=6)
    pic.x_axis = 0.5 * (3 * np.arange(7) + 1.0)
    pic.y_axis = 0.5 * (3 * np.arange(10) + 1.0)
    pic.provenance.update({"display_stride": 3, "full_dims": (30, 20)})
    assert image_rows(pic) == 8                     # samples at rows 1, 4, ..., 22 lie above 24


# --------------------------------------------------------------------------- admission


def test_two_rasters_of_one_sample_at_different_pixel_sizes_draw_together(qtbot):
    p = _sample("zone", "zoom")
    zone, zoom = _image("zone", 40, 50, 0.79), _image("zoom", 30, 20, 0.15)
    _link(p, "src1", "src0", (1.0, 0.0, 12.5, 0.0, 1.0, 9.25))
    v = _view(qtbot)
    reasons = _show(v, p, {"src0": zone, "src1": zoom}, _raster_rows("src0", "src1"))
    assert reasons == {}
    r = v.item_rect("src:src1").normalized()
    assert (r.left(), r.right()) == pytest.approx((12.5 - 0.075, 12.5 + 19.5 * 0.15))
    assert (r.top(), r.bottom()) == pytest.approx((9.25 - 0.075, 9.25 + 29.5 * 0.15))


def test_rows_outside_the_shown_group_are_hidden_with_their_reasons(qtbot):
    """The bottom raster's group is shown; a dataset in no sample, one in the sample but not tied
    to the group, one in another sample and a vector row of any of them stay off."""
    p = _sample("zone", "zoom", "loose")
    other = p.add_sample("OR86")
    p.add_source("/data/elsewhere.tif", label="elsewhere")
    sf.set_sample(p, "src3", other.sample_id)
    p.add_source("/data/plain.tif", label="plain")
    _link(p, "src1", "src0", (1.0, 0.0, 3.0, 0.0, 1.0, 4.0))
    fields = {"src0": _image("zone", 40, 50, 0.79), "src1": _image("zoom", 30, 20, 0.15),
              "src2": _image("loose", 10, 10, 0.2), "src3": _image("elsewhere", 10, 10, 0.2),
              "src4": _image("plain", 10, 10, 0.2)}
    res = {"extrema": [{"x": np.array([2]), "y": np.array([3]), "mod": np.array([1.0]),
                        "arg": np.array([0.0]), "line_id": np.array([-1])}],
           "chains": [], "_shape": (10, 10)}
    v = _view(qtbot)
    reasons = _show(v, p, fields, _raster_rows("src0", "src1", "src2", "src3", "src4")
                    + [("ext:9", "extrema")],
                    extra={"ext:9": RowContent("extrema", result=res, grid_field=fields["src4"],
                                               place=None)})
    assert reasons == {"src:src2": "not tied to zone", "src:src3": "another sample",
                       "src:src4": "not placed in OR90", "ext:9": "not placed in OR90"}


def test_with_the_bottom_raster_unplaced_placements_are_ignored(qtbot):
    p = _sample("zone", "zoom")
    p.add_source("/data/plain.tif", label="plain")
    _link(p, "src1", "src0", (1.0, 0.0, 3.0, 0.0, 1.0, 4.0))
    fields = {"src0": _image("zone", 40, 50, 0.79), "src1": _image("zoom", 30, 20, 0.15),
              "src2": _image("plain", 40, 50, 0.79)}
    v = _view(qtbot)
    reasons = _show(v, p, fields, _raster_rows("src2", "src0", "src1"))
    assert reasons == {"src:src1": "different frame"}            # today's frame rule
    r = v.item_rect("src:src0").normalized()
    assert r.left() == pytest.approx(-0.395)                      # its own axes, no placement


def test_a_placed_dataset_without_a_crs_reads_no_crs_on_a_projected_map(qtbot):
    p = _sample("zone", "zoom")
    _link(p, "src1", "src0", (1.0, 0.0, 3.0, 0.0, 1.0, 4.0))
    fields = {"src0": _image("zone", 40, 50, 0.79), "src1": _image("zoom", 30, 20, 0.15)}
    v = _view(qtbot, crs="EPSG:32613")
    reasons = _show(v, p, fields, _raster_rows("src0", "src1"))
    assert reasons == {"src:src0": "no CRS", "src:src1": "no CRS"}


# --------------------------------------------------------------------------- the placed transform


@pytest.mark.parametrize("stride", [1, 2])
def test_the_outer_pixel_edges_land_where_between_puts_them(qtbot, monkeypatch, stride):
    from dynamix.shell import map_view

    p = _sample("zone", "zoom")
    zone, zoom = _image("zone", 60, 80, 0.79), _image("zoom", 40, 50, 0.15)
    _link(p, "src1", "src0", _rot_mirror(20.0, 15.0))
    monkeypatch.setattr(map_view, "MAX_DIM", 50 // stride)
    v = _view(qtbot)
    _show(v, p, {"src0": zone, "src1": zoom}, _raster_rows("src0", "src1"))
    item = v._items["src:src1"]
    assert (item.width(), item.height()) == (50 // stride, 40 // stride)
    matrix, _u = sf.between(p, "src1", "src0")
    for j, i in ((0, 0), (item.width(), 0), (0, item.height()), (item.width(), item.height())):
        # a drawn block is centred on the sample it shows: half of its own width before it
        x = zoom.x_axis[0] - 0.075 * stride + j * stride * 0.15
        y = zoom.y_axis[0] - 0.075 * stride + i * stride * 0.15
        _assert_rel(_xy(item.mapToView(QtCore.QPointF(j, i))), sf.apply(matrix, x, y), 1e-9)


def _pixel_centre(item, j, i):
    return _xy(item.mapToView(QtCore.QPointF(j + 0.5, i + 0.5)))


def test_every_overlay_lands_on_its_raster(qtbot):
    """Chains, maxima lines, the extrema block image and its ticks, the WTMMM arrows and an ROI
    outline go through the same placement as the raster under them."""
    p = _sample("zone", "zoom")
    zone, zoom = _image("zone", 60, 80, 0.79), _image("zoom", 40, 50, 0.15)
    _link(p, "src1", "src0", _rot_mirror(20.0, 15.0))
    fields = {"src0": zone, "src1": zoom}
    place = placed(p, "src1", fields)
    ext = {"x": np.array([10, 11, 12, 13, 14, 30]), "y": np.array([5, 5, 5, 5, 5, 20]),
           "mod": np.array([1.0, 2.0, 3.0, 2.0, 1.0, 4.0]), "arg": np.zeros(6),
           "line_id": np.array([0, 0, 0, 0, 0, -1])}
    res = {"extrema": [ext], "_shape": (40, 50), "scales": np.array([4.0]),
           "chains": [{"x": np.array([7, 8]), "y": np.array([5, 5]), "tags": []}]}
    extra = {"ext:1": RowContent("extrema", result=res, grid_field=zoom, style=STYLE_EXT,
                                 place=place),
             "chn:1": RowContent("chains", result=res, grid_field=zoom, place=place),
             "roi:r": RowContent("outline", field=zoom, result={"roi": (5, 7, 4, 6)},
                                 place=place)}
    rows = _raster_rows("src0", "src1") + [("ext:1", "extrema"), ("chn:1", "chains"),
                                           ("roi:r", "outline")]
    v = _view(qtbot)
    v.extrema_style["ticks"] = True
    assert _show(v, p, fields, rows, extra) == {}
    raster = v._items["src:src1"]
    blocks, ticks, _arrows = v._vectors["ext:1"]
    assert v.extrema_style["blocks"] and blocks.image is not None
    _assert_rel(_xy(blocks.mapToView(QtCore.QPointF(30.5, 20.5))), _pixel_centre(raster, 30, 20),
                1e-9)
    tx, ty = ticks.getData()
    _assert_rel([tx[0], ty[0]], _pixel_centre(raster, 10, 5), 1e-9)   # a tick starts on its block
    trail = v._vectors["chn:1"][0]
    _assert_rel([trail.xData[0], trail.yData[0]], _pixel_centre(raster, 7, 5), 1e-9)
    outline = v._vectors["roi:r"][0]
    _assert_rel([outline.xData[0], outline.yData[0]],
                _xy(raster.mapToView(QtCore.QPointF(7, 5))), 1e-9)      # the region's corner
    _assert_rel([outline.xData[2], outline.yData[2]],
                _xy(raster.mapToView(QtCore.QPointF(13, 9))), 1e-9)
    # The vector drawing: chains, the lone maximum's dot and the arrows at the WTMMM.
    v.extrema_style["blocks"] = False
    v.update_row("ext:1", extra["ext:1"], 1.0, 2)
    lines, dots, arrows = v._vectors["ext:1"]
    _assert_rel([lines.xData[0], lines.yData[0]], _pixel_centre(raster, 10, 5), 1e-9)
    dx, dy = dots.getData()
    _assert_rel([dx[0], dy[0]], _pixel_centre(raster, 30, 20), 1e-9)
    from dynamix.core.anisotropy import wtmmm_by_scale

    ax, ay = arrows.getData()
    starts = np.column_stack([ax[0::6], ay[0::6]])                 # six points per arrow
    w = wtmmm_by_scale([ext])[0]
    assert len(w["x"]) >= 1
    for c, r in zip(w["x"], w["y"]):
        gap = np.min(np.hypot(*(starts - _pixel_centre(raster, int(c), int(r))).T))
        assert gap < 1e-9 * 30.0


def test_the_scatter_squares_scale_with_the_placement(qtbot):
    p = _sample("zone", "zoom")
    zone, zoom = _image("zone", 60, 80, 0.79), _image("zoom", 40, 50, 0.15)
    _link(p, "src1", "src0", _rot_mirror(20.0, 15.0))
    fields = {"src0": zone, "src1": zoom}
    ext = {"x": np.array([10.2]), "y": np.array([5.4]), "x_sub": np.array([10.2]),
           "y_sub": np.array([5.4]), "mod": np.array([1.0]), "arg": np.zeros(1),
           "line_id": np.array([-1])}
    content = RowContent("extrema", result={"extrema": [ext], "_shape": (40, 50)},
                         grid_field=zoom, place=placed(p, "src1", fields))
    v = _view(qtbot)
    v.extrema_style["subpixel"] = True
    _show(v, p, fields, _raster_rows("src0") + [("ext:1", "extrema")], {"ext:1": content})
    blocks = v._vectors["ext:1"][0]
    assert blocks.opts["size"] == pytest.approx(0.15 * math.sqrt(1.3 * 0.7))


def test_the_info_strip_is_not_painted_and_the_stride_is_taken_on_the_image_rows(qtbot,
                                                                                  monkeypatch):
    from dynamix.shell import map_view

    p = _sample("zone", "cl")
    zone, cl = _image("zone", 60, 80, 0.79), _image("cl", 30, 20, 0.5, strip=6)
    _link(p, "src1", "src0", (1.0, 0.0, 2.0, 0.0, 1.0, 3.0))
    monkeypatch.setattr(map_view, "MAX_DIM", 24)
    v = _view(qtbot)
    _show(v, p, {"src0": zone, "src1": cl}, _raster_rows("src0", "src1"))
    item = v._items["src:src1"]
    assert (item.width(), item.height()) == (20, 24)              # 24 image rows at stride 1
    r = v.item_rect("src:src1").normalized()
    assert r.bottom() == pytest.approx(3.0 - 0.25 + 24 * 0.5)


def test_editing_one_link_redraws_exactly_the_rows_below_it(qtbot, monkeypatch):
    from dynamix.shell import map_view

    painted = []
    real = map_view._RowPainter._paint
    monkeypatch.setattr(map_view._RowPainter, "_paint",
                        lambda self, item, field, s, **kw: (painted.append(field.name),
                                                            real(self, item, field, s, **kw)))
    p = _sample("A", "B", "C", "D")
    fields = {"src0": _image("A", 60, 80, 0.79), "src1": _image("B", 20, 20, 0.15),
              "src2": _image("C", 20, 20, 0.07), "src3": _image("D", 20, 20, 0.15)}
    _link(p, "src1", "src0", (1.0, 0.0, 3.0, 0.0, 1.0, 4.0))
    _link(p, "src2", "src1", (1.0, 0.0, 0.5, 0.0, 1.0, 0.25))
    _link(p, "src3", "src0", (1.0, 0.0, 9.0, 0.0, 1.0, 9.0))
    rows = _raster_rows("src0", "src1", "src2", "src3")
    v = _view(qtbot)
    _show(v, p, fields, rows)
    assert sorted(painted) == ["A", "B", "C", "D"]
    painted.clear()
    _show(v, p, fields, rows)
    assert painted == []
    _link(p, "src1", "src0", (1.0, 0.0, 3.5, 0.0, 1.0, 4.0))
    _show(v, p, fields, rows)
    assert sorted(painted) == ["B", "C"]


# --------------------------------------------------------------------------- interaction


def test_a_click_outside_a_rotated_rasters_image_selects_the_row_under_it(qtbot):
    p = _sample("zone", "tilted")
    zone, tilted = _image("zone", 60, 80, 1.0), _image("tilted", 20, 20, 1.0)
    c, s = math.cos(math.radians(45.0)), math.sin(math.radians(45.0))
    _link(p, "src1", "src0", (c, -s, 40.0, s, c, 20.0))      # turned 45 degrees about (40, 20)
    v = _view(qtbot)
    _show(v, p, {"src0": zone, "src1": tilted}, _raster_rows("src0", "src1"))
    centre = sf.apply(sf.between(p, "src1", "src0")[0], 9.5, 9.5)
    assert v._row_at(*centre) == "src:src1"
    box = v.item_rect("src:src1").normalized()
    corner = (box.left() + 1.0, box.top() + 1.0)              # in the box, off the turned image
    assert v._row_at(*corner) == "src:src0"


def test_the_readout_lists_each_placed_datasets_file_pixel_and_value(qtbot):
    p = _sample("zone", "zoom", "pic")
    zone = _image("zone", 60, 80, 0.79)
    # A window of rows 5..14 and columns 7..18 of a 30 x 40 file.
    zoom = _image("zoom", 10, 12, 0.15)
    zoom.x_axis = 0.15 * (7 + np.arange(12, dtype=np.float64))
    zoom.y_axis = 0.15 * (5 + np.arange(10, dtype=np.float64))
    zoom.provenance.update({"window": {"row_off": 5, "col_off": 7}, "full_dims": (30, 40)})
    # A display picture: samples at file pixels 3k + 1 of a 12 x 15 file.
    pic = _image("pic", 4, 5, 0.2)
    pic.x_axis = 0.2 * (3 * np.arange(5) + 1.0)
    pic.y_axis = 0.2 * (3 * np.arange(4) + 1.0)
    pic.provenance.update({"display_stride": 3, "full_dims": (12, 15)})
    _link(p, "src1", "src0", (1.0, 0.0, 10.0, 0.0, 1.0, 12.0))
    _link(p, "src2", "src0", (1.0, 0.0, 10.0, 0.0, 1.0, 12.0))
    fields = {"src0": zone, "src1": zoom, "src2": pic}
    v = _view(qtbot)
    _show(v, p, fields, _raster_rows("src0", "src1", "src2"))
    # The centre of the zoom's file pixel (column 11, row 8), on the zone's frame.
    x, y = sf.apply(sf.between(p, "src1", "src0")[0], 11 * 0.15, 8 * 0.15)
    text = v._readout_at(x, y)
    assert f"zoom: col 11, row 8 = {zoom.values[3, 4]:.6g}" in text
    col, row = int(round(x / 0.79)), int(round(y / 0.79))
    assert f"zone: col {col}, row {row} = {zone.values[row, col]:.6g}" in text
    assert "pic: col 8, row 6" in text                       # the same point on the picture's file
    assert f"= {pic.values[2, 2]:.6g} (picture)" in text          # its nearest stored sample
    far = v._readout_at(*sf.apply(sf.between(p, "src1", "src0")[0], 0.0, 0.0))
    assert "zoom:" not in far and "zone:" in far                # outside the zoom's window


def test_the_display_member_sets_the_y_direction_and_the_bars_unit(qtbot):
    """The root (in µm, row 0 on top) need not be drawn: the group reads in its frame."""
    p = _sample("zone", "small", "mirror")
    zone = _image("zone", 60, 80, 0.79)
    small = _image("small", 20, 20, 150.0, y_down=False, unit="nm")
    mirror = _image("mirror", 20, 20, 0.15, y_down=False)
    _link(p, "src1", "src0", (1e-3, 0.0, 3.0, 0.0, 1e-3, 4.0))
    _link(p, "src2", "src0", (1.0, 0.0, 5.0, 0.0, -1.0, 9.0))     # a y-up image in a y-down one
    fields = {"src0": zone, "src1": small, "src2": mirror}
    v = _view(qtbot)
    reasons = _show(v, p, fields, _raster_rows("src1", "src2"))
    assert reasons == {}
    assert v.view.yInverted()
    assert v._native_unit() == "μm" and v._unit_metres == pytest.approx(1e-6)
    assert sf.decompose(sf.between(p, "src2", "src0")[0], (0.15, -0.15),
                        (0.79, 0.79))["parity"] == 1                # it reads unmirrored
