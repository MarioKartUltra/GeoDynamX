# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Map view draws the stack's raster rows by georeference in one map CRS."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.model.layer_stack import Row
from dynamix.shell.map_view import MapView, RowContent

STYLE = {"colormap": "viridis", "stretch": "linear", "stretch_pct": 2.0, "hillshade": False,
         "sun_azimuth": 315.0, "sun_altitude": 45.0, "z_factor": 1.0, "levels": "",
         "levels_colors": "", "levels_sieve": 0, "bands": "off", "bands_period": 0.0,
         "bands_phase": 0.0, "bands_k": 6.0, "bands_q": 1.0}


def _utm(ny=40, nx=50, x0=500005.0, y0=4399995.0, d=10.0, crs="EPSG:32613"):
    f = RasterField(name="f", values=np.random.default_rng(0).standard_normal((ny, nx)),
                    frame=LocalFrame(x0=x0, y0=y0, dx=d, dy=d, units="metre"),
                    x_axis=x0 + d * np.arange(nx), y_axis=y0 - d * np.arange(ny))
    if crs:
        f.provenance["crs"] = crs
    return f


def _view(qtbot, crs="EPSG:32613"):
    v = MapView()
    qtbot.addWidget(v)
    v.set_map_crs(crs)
    return v


def test_a_same_crs_raster_sits_on_its_georeferenced_extent(qtbot):
    v = _view(qtbot)
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=_utm(), style=STYLE))
    r = v.item_rect("src:a")
    assert (r.left(), r.right()) == pytest.approx((500000.0, 500500.0))
    assert (min(r.top(), r.bottom()), max(r.top(), r.bottom())) == pytest.approx(
        (4399600.0, 4400000.0))


def test_a_fork_lands_inside_its_parents_roi(qtbot):
    parent = _utm()
    fork = _utm(ny=10, nx=12, x0=500005.0 + 10 * 20, y0=4399995.0 - 10 * 8)   # ROI (8, 20, 10, 12)
    v = _view(qtbot)
    v.show_stack([(Row("src:a", "raster"), True, 1.0), (Row("src:b", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=parent if rid == "src:a" else fork,
                                        style=STYLE))
    r = v.item_rect("src:b")
    assert (r.left(), r.right()) == pytest.approx((500200.0, 500320.0))
    assert max(r.top(), r.bottom()) == pytest.approx(4400000.0 - 80.0)


def test_rows_it_cannot_place_are_greyed_with_a_reason(qtbot):
    v = _view(qtbot)
    reasons = v.show_stack(
        [(Row("src:a", "raster"), True, 1.0), (Row("src:b", "raster"), True, 1.0),
         (Row("prod:1", "product"), True, 1.0)],
        lambda rid: {"src:a": RowContent("raster", field=_utm(crs=None), style=STYLE),
                     "src:b": RowContent("raster", field=_utm(), style=STYLE),
                     "prod:1": RowContent("product", reason="not run")}[rid])
    assert reasons == {"src:a": "no CRS", "prod:1": "not run"}


def test_another_crs_is_reprojected_for_display(qtbot):
    v = _view(qtbot, crs="EPSG:4326")
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=_utm(), style=STYLE))
    r = v.item_rect("src:a")
    assert -105.1 < r.left() < r.right() < -104.9


def test_a_huge_picture_paints_at_most_max_dim(qtbot):
    from dynamix.shell import map_view

    big = _utm(ny=3000, nx=5000)
    v = _view(qtbot)
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=big, style=STYLE))
    assert max(v._items["src:a"].image.shape[:2]) <= map_view.MAX_DIM


def test_a_failed_reprojection_greys_only_that_row(qtbot, monkeypatch):
    from dynamix.shell import map_view

    def boom(*a, **k):
        raise ValueError("bad grid")

    monkeypatch.setattr(map_view, "reproject_for_display", boom)
    v = _view(qtbot, crs="EPSG:4326")
    reasons = v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                           lambda rid: RowContent("raster", field=_utm(), style=STYLE))
    assert reasons["src:a"].startswith("reprojection failed")


def test_no_project_crs_places_by_the_first_frame(qtbot):
    v = _view(qtbot, crs=None)
    a, b = _utm(crs=None), _utm(crs=None, d=5.0)
    reasons = v.show_stack([(Row("src:a", "raster"), True, 1.0), (Row("src:b", "raster"), True, 1.0)],
                           lambda rid: RowContent("raster", field=a if rid == "src:a" else b,
                                                  style=STYLE))
    assert reasons == {"src:b": "different frame"}


def _ext_result():
    ext = {"x": np.array([10, 11, 30]), "y": np.array([5, 5, 20]),
           "mod": np.array([1.0, 2.0, 4.0]), "arg": np.array([0.0, 0.0, np.pi / 2]),
           "line_id": np.array([0, 0, -1])}
    chains = [{"x": np.array([10, 10]), "y": np.array([5, 6]), "mod": np.array([1.0, 1.0]),
               "tags": []}]
    return {"extrema": [ext], "chains": chains, "_shape": (40, 50)}


@pytest.mark.skip(reason="extrema draw as one image on their grid, a pixel per maximum, as the Raster tab draws them (test_extrema_are_one_image_*)")
def test_extrema_are_unconnected_blocks_with_xsmurf_ticks(qtbot):
    v = _view(qtbot)
    field = _utm()
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=_ext_result(), scale_idx=0,
                                        grid_field=field))
    blocks, ticks = v._vectors["ext:1"]
    xs, ys = blocks.getData()
    assert len(xs) == 3                                          # one block per maximum
    tx, ty = ticks.getData()
    # third maximum: arg = pi/2 (down the image = south), length 3 + 30 * 4/4 = 33 px = 330 m
    assert ty[5] == pytest.approx(ty[4] - 330.0) and tx[5] == pytest.approx(tx[4])


def test_chains_are_trails_and_both_hide_with_their_row(qtbot):
    v = _view(qtbot)
    content = lambda rid: RowContent(rid.split(":")[0] == "ext" and "extrema" or "chains",
                                     result=_ext_result(), scale_idx=0, grid_field=_utm())
    v.show_stack([(Row("chn:1", "chains"), True, 1.0), (Row("ext:1", "extrema"), True, 1.0)],
                 content)
    assert v._vectors["chn:1"][0].isVisible() and v._vectors["ext:1"][0].isVisible()
    v.show_stack([(Row("chn:1", "chains"), True, 1.0), (Row("ext:1", "extrema"), False, 1.0)],
                 content)
    assert v._vectors["chn:1"][0].isVisible() and not v._vectors["ext:1"][0].isVisible()


def test_excluded_chains_draw_as_ghosts_and_the_picked_chain_highlights(qtbot):
    v = _view(qtbot)
    res = _ext_result()
    res["chains_excluded"] = [{"x": np.array([20, 21]), "y": np.array([9, 9]), "tags": []}]
    content = lambda rid: RowContent("chains", result=res, scale_idx=0, grid_field=_utm())
    v.show_stack([(Row("chn:1", "chains"), True, 1.0)], content)
    trail, ghosts, picked = v._vectors["chn:1"]
    assert ghosts.isVisible() and np.isfinite(ghosts.getData()[0]).sum() == 2
    v.set_highlight("chn:1", [0])
    assert picked.isVisible() and np.isfinite(picked.getData()[0]).sum() == 2
    res["_show_ghosts"] = False
    v.show_stack([(Row("chn:1", "chains"), True, 1.0)], content)
    assert not v._vectors["chn:1"][1].isVisible()


def test_the_readout_names_map_coordinates_and_the_selected_value(qtbot):
    v = _view(qtbot)
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=_utm(), style=STYLE))
    v.set_selected_row("src:a")
    text = v._readout_at(500005.0, 4399995.0)
    assert "500005" in text and "4399995" in text and "=" in text
    assert v._row_at(500005.0, 4399995.0) == "src:a"


def test_a_bare_array_without_coordinates_is_greyed(qtbot):
    v = _view(qtbot, crs=None)
    reasons = v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                           lambda rid: RowContent("raster", field=np.zeros((4, 5)), style=STYLE))
    assert reasons == {"src:a": "no coordinates"}


def test_extrema_on_a_bare_array_are_greyed(qtbot):
    v = _view(qtbot, crs=None)
    reasons = v.show_stack(
        [(Row("ext:1", "extrema"), True, 1.0), (Row("chn:1", "chains"), True, 1.0)],
        lambda rid: RowContent("extrema" if rid.startswith("ext") else "chains",
                               result=_ext_result(), grid_field=np.zeros((40, 50))))
    assert reasons == {"ext:1": "no coordinates", "chn:1": "no coordinates"}


def _bar(v):
    return v.scale_bar.size, v.scale_bar.text.toPlainText()


def test_the_scale_bar_reads_ground_distance_on_a_geographic_map(qtbot):
    """Degrees convert to metres at the view centre's latitude: at 60 deg a 20-degree-wide view
    is about 1113 km across, so a quarter of it rounds to 200 km = 3.593 degrees of longitude."""
    v = _view(qtbot, crs="EPSG:4326")
    v.view.setRange(xRange=(-10.0, 10.0), yRange=(55.0, 65.0), padding=0)
    v._update_scale_bar()
    size, text = _bar(v)
    width = v.view.viewRange()[0][1] - v.view.viewRange()[0][0]
    lat = sum(v.view.viewRange()[1]) / 2
    metres = width * np.pi * 6378137.0 / 180.0 * np.cos(np.radians(lat))
    from dynamix.shell.canvas import nice_round_scalebar
    _label, want = nice_round_scalebar(metres)
    assert text == (f"{want / 1000:g} km" if want >= 1000 else f"{want:g} m")
    assert size == pytest.approx(want / (np.pi * 6378137.0 / 180.0 * np.cos(np.radians(lat))))


def test_the_scale_bar_reads_metres_on_a_projected_map(qtbot):
    v = _view(qtbot)
    v.view.setRange(xRange=(500000.0, 505000.0), yRange=(4395000.0, 4400000.0), padding=0)
    v._update_scale_bar()
    size, text = _bar(v)
    from dynamix.shell.canvas import nice_round_scalebar
    width = v.view.viewRange()[0][1] - v.view.viewRange()[0][0]
    _label, want = nice_round_scalebar(width)
    assert size == pytest.approx(want)
    assert text == (f"{want / 1000:g} km" if want >= 1000 else f"{want:g} m")


def test_without_a_map_crs_the_scale_bar_follows_the_first_frame(qtbot):
    from dynamix.core.frames import GeographicFrame

    f = RasterField(name="g", values=np.zeros((20, 30)), frame=GeographicFrame(),
                    x_axis=np.linspace(-30.0, 12.0, 30), y_axis=np.linspace(-23.0, 19.0, 20))
    v = _view(qtbot, crs=None)
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=f, style=STYLE))
    v.view.setRange(xRange=(-30.0, 12.0), yRange=(-23.0, 19.0), padding=0)
    v._update_scale_bar()
    assert _bar(v)[1].endswith(" km")


def test_an_unchanged_row_is_not_repainted(qtbot, monkeypatch):
    """A live preview redraws the selected layer's rows on every tick: a row whose content and
    style did not move keeps its image."""
    from dynamix.shell import map_view

    painted = []
    real = map_view._RowPainter._paint
    monkeypatch.setattr(map_view._RowPainter, "_paint",
                        lambda self, item, field, s, **kw: (painted.append(1),
                                                            real(self, item, field, s, **kw)))
    v = _view(qtbot)
    field = _utm()
    content = lambda rid: RowContent("raster", field=field, style=STYLE)
    v.show_stack([(Row("src:a", "raster"), True, 1.0)], content)
    v.update_row("src:a", content("src:a"), opacity=0.5, z=0)
    assert painted == [1] and v._items["src:a"].opacity() == 0.5
    v.update_row("src:a", RowContent("raster", field=field, style={**STYLE, "colormap": "magma"}))
    assert painted == [1, 1]


@pytest.mark.skip(reason="extrema draw as one image on their grid, a pixel per maximum, as the Raster tab draws them (test_extrema_are_one_image_*)")
def test_a_copy_of_the_result_with_the_same_extrema_is_not_redrawn(qtbot):
    """A lazy output landing hands over a copy of the result around the same extrema."""
    v = _view(qtbot)
    field, res = _utm(), _ext_result()
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0), (Row("chn:1", "chains"), True, 1.0)],
                 lambda rid: RowContent("extrema" if rid.startswith("ext") else "chains",
                                        result=res, grid_field=field))
    blocks, trail = v._vectors["ext:1"][0], v._vectors["chn:1"][0]
    calls = []
    blocks.setData = lambda *a, **k: calls.append("ext")
    trail.setData = lambda *a, **k: calls.append("chn")
    copy = {**res, "raster_out": np.zeros((40, 50))}
    v.update_row("ext:1", RowContent("extrema", result=copy, grid_field=field))
    v.update_row("chn:1", RowContent("chains", result=copy, grid_field=field))
    assert calls == []


@pytest.mark.skip(reason="extrema draw as one image on their grid, a pixel per maximum, as the Raster tab draws them (test_extrema_are_one_image_*)")
def test_group_colours_and_modulus_colours_mix_per_point(qtbot):
    v = _view(qtbot)
    res = _ext_result()
    v.extrema_style = {**v.extrema_style, "colour": "group"}
    res["chains"] = [{"x": np.array([10]), "y": np.array([5]), "mod": np.array([1.0]),
                      "tags": [], "group_color": (255, 0, 0)}]
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=res, grid_field=_utm()))
    brushes = v._vectors["ext:1"][0].data["brush"]
    assert len(brushes) == 3


@pytest.mark.skip(reason="the Map draws the Raster tab's chains, dots and WTMMM arrows (test_h_lines_draw_as_one_polyline_per_row_in_the_h_chain_colour and the tests after it)")
def test_extrema_are_one_image_a_pixel_per_maximum_with_xsmurf_ticks(qtbot):
    """Panning stays as quick as on the Raster tab: the maxima are one image on their grid."""
    v = _view(qtbot)
    v.extrema_style = {**v.extrema_style, "ticks": True}
    field = _utm()
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=_ext_result(), scale_idx=0,
                                        grid_field=field, style={"show_isolated": True}))
    blocks, ticks, _arrows = v._vectors["ext:1"]
    lit = np.argwhere(blocks.image[..., 3] > 0)            # image axes are (col, row)
    assert sorted(map(tuple, lit)) == [(10, 5), (11, 5), (30, 20)]
    r = blocks.mapRectToView(blocks.boundingRect())
    assert (r.left(), r.right()) == pytest.approx((500000.0, 500500.0))
    tx, ty = ticks.getData()
    # third maximum: arg = pi/2 (down the image = south), length 3 + 30 * 4/4 = 33 px = 330 m
    assert ty[5] == pytest.approx(ty[4] - 330.0) and tx[5] == pytest.approx(tx[4])


@pytest.mark.skip(reason="the Map draws the Raster tab's chains, dots and WTMMM arrows (test_h_lines_draw_as_one_polyline_per_row_in_the_h_chain_colour and the tests after it)")
def test_extrema_images_colour_by_group_over_modulus(qtbot):
    v = _view(qtbot)
    v.extrema_style = {**v.extrema_style, "colour": "group"}
    res = _ext_result()
    res["chains"] = [{"x": np.array([10]), "y": np.array([5]), "mod": np.array([1.0]),
                      "tags": [], "group_color": (255, 0, 0)}]
    from dynamix.geo.extrema_draw import group_rgb

    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=res, grid_field=_utm()))
    img = v._vectors["ext:1"][0].image
    want = group_rgb(res["chains"], 0, np.array([10, 11, 30]), np.array([5, 5, 20]))
    for (c, r), g in zip([(10, 5), (11, 5), (30, 20)], want):
        if g[0] >= 0:
            assert tuple(img[c, r, :3]) == tuple(g)
        assert img[c, r, 3] == 255


@pytest.mark.skip(reason="the Map draws the Raster tab's chains, dots and WTMMM arrows (test_h_lines_draw_as_one_polyline_per_row_in_the_h_chain_colour and the tests after it)")
def test_extrema_images_are_not_redrawn_for_a_copy_of_the_result(qtbot):
    v = _view(qtbot)
    field, res = _utm(), _ext_result()
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0), (Row("chn:1", "chains"), True, 1.0)],
                 lambda rid: RowContent("extrema" if rid.startswith("ext") else "chains",
                                        result=res, grid_field=field))
    blocks, trail = v._vectors["ext:1"][0], v._vectors["chn:1"][0]
    calls = []
    blocks.setImage = lambda *a, **k: calls.append("ext")
    trail.setData = lambda *a, **k: calls.append("chn")
    copy = {**res, "raster_out": np.zeros((40, 50))}
    v.update_row("ext:1", RowContent("extrema", result=copy, grid_field=field))
    v.update_row("chn:1", RowContent("chains", result=copy, grid_field=field))
    assert calls == []


@pytest.mark.skip(reason="the Map draws the Raster tab's chains, dots and WTMMM arrows (test_h_lines_draw_as_one_polyline_per_row_in_the_h_chain_colour and the tests after it)")
def test_subpixel_extrema_keep_their_squares(qtbot):
    v = _view(qtbot)
    v.extrema_style = {**v.extrema_style, "subpixel": True}
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=_ext_result(), grid_field=_utm()))
    xs, _ys = v._vectors["ext:1"][0].getData()
    assert len(xs) == 3


def _three_band(crs="EPSG:32613"):
    f = _utm(crs=crs)
    return dataclasses.replace(f, values=np.stack([f.values, 2 * f.values, 3 * f.values], -1))


def test_a_reprojected_composite_draws_as_rgba(qtbot):
    v = _view(qtbot, crs="EPSG:4326")
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=_three_band(), style=STYLE,
                                        composite={"r": 0, "g": 1, "b": 2}))
    img = v._items["src:a"].image
    assert img.ndim == 3 and img.shape[-1] == 4


def test_a_reprojected_hillshade_keeps_its_native_spacing(qtbot):
    """A plane rising 0.5 per 10 m pixel shades the same whether or not the Map reprojects it."""
    f = _utm()
    f = dataclasses.replace(f, values=np.tile(0.5 * np.arange(f.values.shape[1]),
                                              (f.values.shape[0], 1)))
    style = {**STYLE, "hillshade": True}
    shades = []
    for crs in ("EPSG:32613", "EPSG:4326"):
        v = _view(qtbot, crs=crs)
        v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                     lambda rid: RowContent("raster", field=f, style=style))
        img = v._items["src:a"].image.astype(np.float64)
        shades.append(img[..., 0][img[..., 3] > 0].mean())
    assert abs(shades[0] - shades[1]) < 6.0


def test_the_warp_cache_holds_one_entry_per_row_and_prunes_with_the_row(qtbot):
    v = _view(qtbot, crs="EPSG:4326")
    a, b = _utm(), _utm()
    for f in (a, b):
        v.update_row("src:a", RowContent("raster", field=f, style=STYLE), 1.0, 0)
    assert list(v._warp_cache) == ["src:a"] and v._warp_cache["src:a"][0] is b.values
    v.show_stack([(Row("chn:1", "chains"), True, 1.0)],
                 lambda rid: RowContent("chains", result=_ext_result(), grid_field=_utm()))
    assert not v._warp_cache and "src:a" not in v._painters and "chn:1" in v._chain_rows
    v.show_stack([], lambda rid: None)
    assert not v._chain_rows


def test_the_readout_falls_back_to_the_dataset_row(qtbot):
    v = _view(qtbot)
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=_utm(), style=STYLE))
    v.set_selected_row("prod:1", fallback="src:a")
    assert "src:a = " in v._readout_at(500105.0, 4399905.0)


def test_an_unresolvable_map_crs_does_not_raise(qtbot):
    v = MapView()
    qtbot.addWidget(v)
    v.set_map_crs("not a crs")
    assert v._unit_metres == 1.0


def test_a_reference_layer_is_one_item_with_its_parts_separated(qtbot):
    from dynamix.geo.vectors import Feature, VectorLayer

    v = _view(qtbot)
    layer = VectorLayer(name="r", kind="polyline", crs="EPSG:32613", bounds=(0, 0, 5, 5),
                        features=[Feature(parts=[np.array([[0.0, 0.0], [1.0, 1.0]]),
                                                 np.array([[2.0, 2.0], [3.0, 3.0]])]),
                                  Feature(parts=[np.array([[4.0, 4.0], [5.0, 5.0]])])])
    v.set_overlays(references=[layer])
    assert len(v._overlay_items) == 1
    x, _y = v._overlay_items[0].getData()
    assert len(x) == 8 and np.isnan(x).sum() == 2


@pytest.mark.skip(reason="the Map draws the Raster tab's chains, dots and WTMMM arrows (test_h_lines_draw_as_one_polyline_per_row_in_the_h_chain_colour and the tests after it)")
def test_a_non_finite_modulus_scalar_still_draws(qtbot):
    v = _view(qtbot)
    v.extrema_style = {**v.extrema_style, "mode": "q", "q": -1.0, "subpixel": True}
    res = _ext_result()
    res["extrema"][0]["mod"] = np.array([0.0, 2.0, 4.0])
    with np.errstate(divide="ignore"):
        v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                     lambda rid: RowContent("extrema", result=res, grid_field=_utm()))
    xs, _ys = v._vectors["ext:1"][0].getData()
    assert len(xs) == 3


def _line_result():
    """One chain of five maxima with a modulus peak in the middle, and one isolated maximum."""
    ext = {"x": np.array([10, 11, 12, 13, 14, 30]), "y": np.array([5, 5, 5, 5, 5, 20]),
           "mod": np.array([1.0, 2.0, 3.0, 2.0, 1.0, 4.0]), "arg": np.zeros(6),
           "line_id": np.array([0, 0, 0, 0, 0, -1])}
    return {"extrema": [ext], "chains": [], "_shape": (40, 50), "scales": np.array([4.0])}


STYLE_EXT = {**STYLE, "color_hchain": "#ff0000", "color_extrema": "#00ff00", "point_size": 3.0,
             "arrows": "wtmmm"}


def _lines_view(qtbot):
    """A map drawing the extrema as polylines (the vector representation), off by default."""
    v = _view(qtbot)
    v.extrema_style["blocks"] = False
    return v


def test_extrema_draw_as_pixel_blocks_by_default_in_their_group_colour(qtbot):
    """Every view shows the raster representation unless asked for the vector lines: the Map's
    default is the block image, and a maximum on the chain a tagged maxima line passes through
    takes the group's colour there. The lone maximum waits for the layer's Isolated maxima."""
    v = _view(qtbot)
    assert v.extrema_style["blocks"] is True
    res = _line_result()
    res["chains"] = [{"x": np.array([12]), "y": np.array([5]), "mod": np.array([3.0]),
                      "tags": ["group:edge"], "group_color": (220, 60, 60)}]
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=res, grid_field=_utm(), style=STYLE_EXT))
    blocks = v._vectors["ext:1"][0]
    img = blocks.image                                               # (col, row, rgba)
    lit = img[..., 3] > 0
    assert lit.sum() == 5                                            # one pixel per maximum on a chain
    assert all(tuple(img[c, 5, :3]) == (220, 60, 60) for c in (10, 11, 12, 13, 14))   # the chain
    assert not lit[30, 20]


def _blocks_row(v, res, style):
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=res, grid_field=_utm(), style=style))
    return v._vectors["ext:1"]


def test_pixel_blocks_take_the_layers_colours(qtbot):
    """The Map paints a maximum as the Raster tab does: the layer's Maxima colour, the negative
    colour where the Sign knob marked it, and no tick per maximum."""
    res = _line_result()
    res["extrema"][0]["sign"] = np.array([1, 1, -1, 1, 1, 1])
    v = _view(qtbot)
    blocks, ticks, _arrows = _blocks_row(v, res, {**STYLE_EXT, "color_hchain_neg": "#0000ff"})
    img = blocks.image                                               # (col, row, rgba)
    assert [tuple(img[c, 5, :3]) for c in (10, 11, 13, 14)] == [(0, 255, 0)] * 4
    assert tuple(img[12, 5, :3]) == (0, 0, 255)
    assert not ticks.isVisible()


def test_pixel_blocks_carry_arrows_on_the_wtmmm_in_the_arrow_colour(qtbot):
    from dynamix.core.anisotropy import wtmmm_by_scale

    res = _line_result()
    v = _view(qtbot)
    _blocks, _ticks, arrows = _blocks_row(v, res, {**STYLE_EXT, "color_arrows": "#ff00ff"})
    w = wtmmm_by_scale(res["extrema"])[0]
    ax, ay = arrows.getData()
    starts = np.array(sorted(zip(ax[0::6], ay[0::6])))        # six points per arrow, shaft first
    want = np.array(sorted(zip(500005.0 + 10.0 * np.asarray(w["x"], float),
                               4399995.0 - 10.0 * np.asarray(w["y"], float))))
    assert 1 <= len(want) < len(res["extrema"][0]["x"])       # fewer arrows than maxima
    np.testing.assert_allclose(starts, want)
    assert arrows.opts["pen"].color().name() == "#ff00ff"


def test_pixel_blocks_follow_the_layers_arrow_mode(qtbot):
    v = _view(qtbot)
    _blocks, _ticks, arrows = _blocks_row(v, _line_result(), {**STYLE_EXT, "arrows": "off"})
    ax, _ay = arrows.getData()
    assert ax is None or len(ax) == 0
    v.update_row("ext:1", RowContent("extrema", result=_line_result(), grid_field=_utm(),
                                     style={**STYLE_EXT, "arrows": "all"}), 1.0, 0)
    ax, _ay = v._vectors["ext:1"][2].getData()
    assert len(ax) == 6 * 6                                   # an arrow at each of the six maxima


def test_pixel_blocks_hide_the_isolated_maxima_until_the_layer_shows_them(qtbot):
    v = _view(qtbot)
    blocks = _blocks_row(v, _line_result(), STYLE_EXT)[0]
    assert blocks.image[30, 20, 3] == 0 and (blocks.image[..., 3] > 0).sum() == 5
    v.update_row("ext:1", RowContent("extrema", result=_line_result(), grid_field=_utm(),
                                     style={**STYLE_EXT, "show_isolated": True}), 1.0, 0)
    blocks = v._vectors["ext:1"][0]
    assert tuple(blocks.image[30, 20]) == (0, 255, 0, 255)


def test_the_modulus_ramp_and_the_ticks_stay_as_styles(qtbot):
    """xsmurf's drawing, a tick from every maximum over a modulus ramp, is a style of the row."""
    v = _view(qtbot)
    v.extrema_style = {**v.extrema_style, "colour": "modulus", "ticks": True}
    blocks, ticks, _arrows = _blocks_row(v, _line_result(), {**STYLE_EXT, "show_isolated": True})
    assert ticks.isVisible() and len(ticks.getData()[0]) == 12
    assert len({tuple(blocks.image[c, 5, :3]) for c in (10, 11, 12)}) == 3    # three moduli, three colours


def test_a_regrouped_result_repaints_the_blocks(qtbot):
    """A group painted onto the maxima lines gives a new list of lines around the same extrema:
    the chain takes the group's colour on the Map at once."""
    v = _view(qtbot)
    field, res = _utm(), _line_result()
    row = lambda result: RowContent("extrema", result=result, grid_field=field, style=STYLE_EXT)
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)], lambda rid: row(res))
    grouped = {**res, "chains": [{"x": np.array([12]), "y": np.array([5]), "mod": np.array([3.0]),
                                  "tags": ["group:edge"], "group_color": (220, 60, 60)}]}
    v.update_row("ext:1", row(grouped), 1.0, 0)
    assert tuple(v._vectors["ext:1"][0].image[12, 5, :3]) == (220, 60, 60)


def test_a_result_reduced_to_its_level_paints_a_group_where_its_line_is_at_that_level(qtbot):
    """The extrema of the level on show alone, that level in ``_scale_idx``: a tagged line is
    looked up there, where it lies on another chain than at the finest level."""
    v = _view(qtbot)
    ext = {"x": np.array([10, 11, 12, 10, 11, 12]), "y": np.array([5, 5, 5, 9, 9, 9]),
           "mod": np.ones(6), "arg": np.zeros(6), "line_id": np.array([0, 0, 0, 1, 1, 1])}
    moved = {"x": np.array([11, 11]), "y": np.array([5, 9]), "mod": np.ones(2), "tags": ["group:edge"],
             "group_color": (220, 60, 60)}
    reduced = {"extrema": [ext], "_scale_idx": 1, "chains": [moved], "_shape": (40, 50),
               "scales": np.array([4.0, 8.0])}
    img = _blocks_row(v, reduced, STYLE_EXT)[0].image
    assert [tuple(img[c, 9, :3]) for c in (10, 11, 12)] == [(220, 60, 60)] * 3
    assert [tuple(img[c, 5, :3]) for c in (10, 11, 12)] == [(0, 255, 0)] * 3


def test_h_lines_draw_as_one_polyline_per_row_in_the_h_chain_colour(qtbot):
    v = _lines_view(qtbot)
    res = _line_result()
    ext = res["extrema"][0]
    for k, more in (("x", [20, 21]), ("y", [8, 8]), ("mod", [1.0, 1.0]), ("arg", [0.0, 0.0]),
                    ("line_id", [1, 1])):                  # a second line of two points
        ext[k] = np.concatenate([ext[k], more])
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=res, grid_field=_utm(),
                                        style=STYLE_EXT))
    lines, _dots, _arrows = v._vectors["ext:1"]
    x, y = lines.xData, lines.yData
    assert np.isnan(x).sum() == 1 and len(x) == 8          # two runs, one NaN between them
    assert x[0] == pytest.approx(500105.0) and y[0] == pytest.approx(4399945.0)
    assert lines.opts["pen"].color().name() == "#ff0000"


def test_isolated_maxima_are_dots_and_arrows_sit_only_on_the_wtmmm(qtbot):
    from dynamix.core.anisotropy import wtmmm_by_scale

    v = _lines_view(qtbot)
    res = _line_result()
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=res, grid_field=_utm(),
                                        style=STYLE_EXT))
    _lines, dots, arrows = v._vectors["ext:1"]
    dx, dy = dots.getData()
    assert list(dx) == [pytest.approx(500305.0)] and list(dy) == [pytest.approx(4399795.0)]
    assert not dots.isVisible()                                  # isolated maxima hide by default
    v.update_row("ext:1", RowContent("extrema", result=res, grid_field=_utm(),
                                     style={**STYLE_EXT, "show_isolated": True}), 1.0, 0)
    assert v._vectors["ext:1"][1].isVisible()
    w = wtmmm_by_scale(res["extrema"])[0]
    ax, ay = arrows.getData()
    starts = np.array(sorted(zip(ax[0::6], ay[0::6])))        # six points per arrow, shaft first
    want = np.array(sorted(zip(500005.0 + 10.0 * np.asarray(w["x"], float),
                               4399995.0 - 10.0 * np.asarray(w["y"], float))))
    assert len(want) >= 1
    np.testing.assert_allclose(starts, want)


def test_arrows_follow_the_layers_arrow_mode(qtbot):
    v = _lines_view(qtbot)
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=_line_result(), grid_field=_utm(),
                                        style={**STYLE_EXT, "arrows": "off"}))
    _lines, _dots, arrows = v._vectors["ext:1"]
    ax, _ay = arrows.getData()
    assert ax is None or len(ax) == 0


def test_extrema_lines_are_not_redrawn_for_a_copy_of_the_result(qtbot):
    v = _lines_view(qtbot)
    field, res = _utm(), _line_result()
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=res, grid_field=field, style=STYLE_EXT))
    assert len(v._vectors["ext:1"]) == 3                   # lines, dots, arrows
    lines = v._vectors["ext:1"][0]
    calls = []
    lines.setData = lambda *a, **k: calls.append(1)
    v.update_row("ext:1", RowContent("extrema", result={**res, "raster_out": np.zeros((40, 50))},
                                     grid_field=field, style=STYLE_EXT))
    assert calls == []


def test_h_lines_take_the_layers_line_width(qtbot):
    v = _lines_view(qtbot)
    v.show_stack([(Row("ext:1", "extrema"), True, 1.0)],
                 lambda rid: RowContent("extrema", result=_line_result(), grid_field=_utm(),
                                        style={**STYLE_EXT, "line_width": 2.5}))
    lines = v._vectors["ext:1"][0]
    assert lines.opts["pen"].widthF() == pytest.approx(2.5)


def test_the_map_bar_takes_the_layers_axis_step(qtbot):
    from dynamix.core.wavelet_profiles import Profile
    from dynamix.shell.wavelet_bar import DraggableScaleBar

    v = _view(qtbot)
    v.resize(600, 400)
    v.show()
    qtbot.wait(20)                                                   # the layout settles
    v.view.setRange(xRange=(500000, 500600), yRange=(4399400, 4400000), padding=0)
    x = np.linspace(-40.0, 40.0, 401)
    prof = Profile(x_px=x, psi=-x * np.exp(-x * x / 50.0) / 5.0, scale_px=10.0,
                   lambda_px=20.0, family="t")
    v.set_wavelet_profile(prof, "200 m", 10.0)                      # 10 m pixels
    (x0, x1), _y = v.view.viewRange()                                # the aspect lock widens x
    px_per_unit = v.view.width() / (x1 - x0)
    assert v.wavelet_bar.bracket_px() == pytest.approx(200.0 * px_per_unit, rel=0.02)
    assert isinstance(v.scale_bar, DraggableScaleBar)


def test_the_scale_bars_units_choice_fixes_its_unit(qtbot):
    v = _view(qtbot)
    v.view.setRange(xRange=(500000.0, 505000.0), yRange=(4395000.0, 4400000.0), padding=0)
    v.scale_bar.set_style({"units": "m"})
    v._update_scale_bar()
    assert _bar(v)[1].endswith(" m")
    v.scale_bar.set_style({"units": "km"})
    v._update_scale_bar()
    assert _bar(v)[1].endswith(" km")


def test_a_frame_in_microns_reads_on_the_distance_bar_in_the_bars_units(qtbot):
    """An SEM map placed without a map CRS has micron axes: the Map's distance bar converts them
    like the Raster tab's (auto picks μm, mm is mm, px is the layer's pixels at its pixel size,
    native is the frame's own μm) instead of reading the map units as pixels."""
    rows, cols = (np.arange(40) + 0.5) * 0.79, (np.arange(50) + 0.5) * 0.79
    image = RasterField(name="cl", values=np.zeros((40, 50)),
                        frame=LocalFrame(dx=0.79, dy=0.79, units="µm"), x_axis=cols, y_axis=rows)
    v = _view(qtbot, crs=None)
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=image, style=STYLE))
    v.set_pixel_metres(0.79e-6)
    v.view.setRange(xRange=(0.0, 20.0), yRange=(0.0, 16.0), padding=0)
    assert v._unit_metres == pytest.approx(1e-6)
    for choice, ending in (("auto", " μm"), ("mm", " mm"), ("px", " px"), ("native", " μm"), ("μm", " μm")):
        v.scale_bar.set_style({"units": choice})
        v._update_scale_bar()
        assert _bar(v)[1].endswith(ending), (choice, _bar(v)[1])
    v.scale_bar.set_style({"units": "μm"})
    v._update_scale_bar()
    size, text = _bar(v)
    assert text == "5 μm" and size == pytest.approx(5.0)          # a quarter of ~20 μm, in map units
    v.scale_bar.set_style({"units": "px"})
    v._update_scale_bar()
    size, text = _bar(v)
    assert text == "5 px" and size == pytest.approx(5 * 0.79)      # 5 pixels of 0.79 μm


def test_a_plain_image_draws_its_rows_downward_and_a_georeferenced_field_keeps_the_map_s_y(qtbot):
    rows, cols = np.arange(40) + 0.5, np.arange(50) + 0.5
    image = RasterField(name="i", values=np.zeros((40, 50)), frame=LocalFrame(units="px"),
                        x_axis=cols, y_axis=rows)                       # y grows down the rows
    v = _view(qtbot, crs=None)
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=image, style=STYLE))
    assert v.view.yInverted()                                           # row 0 at the top, as the Raster tab
    v = _view(qtbot)                                                    # a projected field on its CRS: y up
    v.show_stack([(Row("src:a", "raster"), True, 1.0)],
                 lambda rid: RowContent("raster", field=_utm(), style=STYLE))
    assert not v.view.yInverted()


def test_the_map_wears_the_theme(qtbot):
    """The surround behind the layers, the axes, the distance bar and the two pens that follow a
    role take the theme at construction and on a live change (``apply_theme_roles``, which the
    window calls on a pick and on a watched-file reload); each pen keeps its width and style, a
    bar colour picked from the bar's menu stays, and the data colours never move."""
    from PySide6 import QtCore, QtWidgets

    import pyqtgraph as pg

    from dynamix.shell.theme import RESTRAINED_DARK, apply_theme, load_theme

    app = QtWidgets.QApplication.instance()
    v = _view(qtbot)
    content = lambda rid: RowContent("chains", result=_ext_result(), scale_idx=0, grid_field=_utm())
    v.show_stack([(Row("chn:1", "chains"), True, 1.0)], content)
    trail, ghosts, picked = v._vectors["chn:1"]
    data = pg.mkPen(trail.opts["pen"]).color().getRgb()[:3]
    assert v.plot.backgroundBrush().color().name() == RESTRAINED_DARK.surround
    assert v.scale_bar.colour().name() == RESTRAINED_DARK.scale_bar
    light = load_theme("light")
    try:
        apply_theme(app, light)
        v.apply_theme_roles()
        assert v.plot.backgroundBrush().color().name() == light.surround
        for side in ("left", "bottom"):
            assert v.plot.getAxis(side).textPen().color().name() == light.ink
            assert v.plot.getAxis(side).pen().color().name() == light.ink_muted
        assert v.scale_bar.colour().name() == light.scale_bar
        assert v.scale_bar.bar.pen().color().name() == light.scale_bar
        assert ghosts.opts["pen"].color().name() == light.ink_muted
        assert ghosts.opts["pen"].style() == QtCore.Qt.PenStyle.DashLine
        assert picked.opts["pen"].color().name() == light.selection_accent and picked.opts["pen"].widthF() == 2.0
        assert pg.mkPen(trail.opts["pen"]).color().getRgb()[:3] == data       # the chains' own colour stays
        fresh = _view(qtbot)                                    # built under the light theme
        fresh.show_stack([(Row("chn:1", "chains"), True, 1.0)], content)
        assert fresh.plot.backgroundBrush().color().name() == light.surround
        assert fresh._vectors["chn:1"][1].opts["pen"].color().name() == light.ink_muted
        assert fresh.scale_bar.colour().name() == light.scale_bar
        v.scale_bar.set_style({"color": "#123456"})
        apply_theme(app, RESTRAINED_DARK)
        v.apply_theme_roles()
        assert v.scale_bar.colour().name() == "#123456"         # the user's pick stays
        assert v.plot.backgroundBrush().color().name() == RESTRAINED_DARK.surround
        assert ghosts.opts["pen"].color().name() == RESTRAINED_DARK.ink_muted
    finally:
        apply_theme(app, RESTRAINED_DARK)
