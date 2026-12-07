# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Raster canvas and the Map under the layer's extrema ramp: each maximum's pixel in the
colour the one painter gives it, a group's colour over the ramp, the single colour back when the
ramp is off; the layer's tags that carry the choice."""
import numpy as np
import pytest

from dynamix.geo.extrema_draw import maxima_scalars, ramp_rgb


def _result():
    """One chain of four maxima with rising moduli, one of four with equal moduli, one isolated."""
    ext = {"x": np.array([2, 3, 4, 5, 2, 3, 4, 5, 7], dtype=np.int64),
           "y": np.array([3, 3, 3, 3, 5, 5, 5, 5, 1], dtype=np.int64),
           "mod": np.array([1.0, 2.0, 4.0, 8.0, 3.0, 3.0, 3.0, 3.0, 16.0]), "arg": np.zeros(9),
           "line_id": np.array([0, 0, 0, 0, 1, 1, 1, 1, -1], dtype=np.int64)}
    return {"extrema": [ext], "chains": [], "_shape": (8, 8), "scales": np.array([1.0])}, ext


def _expected(result, ext, by, table, limits=None):
    rgb, _finite = ramp_rgb(maxima_scalars(result, ext, 0, by), table, limits)
    return {(int(x), int(y)): [*map(int, c), 255] for x, y, c in zip(ext["x"], ext["y"], rgb)}


def test_the_canvas_paints_each_maximum_through_the_ramp(qtbot):
    from dynamix.shell.canvas import EXTREMA_COLOR, Canvas, ramp_table

    canvas = Canvas()
    qtbot.addWidget(canvas)
    result, ext = _result()
    canvas.set_result(result, 0)
    canvas.set_extrema_ramp("modulus", "viridis", None)
    want = _expected(result, ext, "modulus", ramp_table("viridis"))
    pixels = canvas.extrema_raster_item.image                       # (x, y, rgba)
    assert [pixels[x, 3].tolist() for x in (2, 3, 4, 5)] == [want[(x, 3)] for x in (2, 3, 4, 5)]
    assert len({tuple(pixels[x, 3]) for x in (2, 3, 4, 5)}) == 4    # four moduli, four colours
    assert canvas.isolated_raster_item.image[7, 1].tolist() == want[(7, 1)]
    assert pixels[0, 0].tolist() == [0, 0, 0, 0]                    # no maximum, no paint
    canvas.set_extrema_ramp("modulus", "viridis", (1.0, 2.0))       # log2 M between 1 and 2
    want = _expected(result, ext, "modulus", ramp_table("viridis"), (1.0, 2.0))
    pixels = canvas.extrema_raster_item.image
    assert pixels[4, 3].tolist() == pixels[5, 3].tolist() == want[(5, 3)]     # both above the range
    canvas.set_extrema_ramp(None)
    assert canvas.extrema_raster_item.image[3, 3].tolist() == [*EXTREMA_COLOR, 255]


def test_a_new_result_is_painted_through_the_ramp_already_set(qtbot):
    from dynamix.shell.canvas import Canvas, ramp_table

    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_extrema_ramp("modulus", "viridis", None)
    result, ext = _result()
    canvas.set_result(result, 0)
    want = _expected(result, ext, "modulus", ramp_table("viridis"))
    assert canvas.extrema_raster_item.image[5, 3].tolist() == want[(5, 3)]


def test_a_group_paints_over_the_ramp_and_a_number_less_maximum_keeps_the_single_colour(qtbot):
    from dynamix.shell.canvas import EXTREMA_COLOR, Canvas, ramp_table

    canvas = Canvas()
    qtbot.addWidget(canvas)
    result, ext = _result()
    line = {"x": np.array([3]), "y": np.array([5]), "mod": np.array([3.0]), "tags": ["group:edge"],
            "group_color": (220, 60, 60)}
    canvas.set_result({**result, "chains": [line]}, 0)
    canvas.set_extrema_ramp("modulus", "viridis", None)
    pixels = canvas.extrema_raster_item.image
    assert [pixels[x, 5].tolist() for x in (2, 3, 4, 5)] == [[220, 60, 60, 255]] * 4
    assert pixels[2, 3].tolist() == _expected(result, ext, "modulus", ramp_table("viridis"))[(2, 3)]
    canvas.set_extrema_ramp("sign", "viridis", None)                # this result carries no sign
    assert canvas.extrema_raster_item.image[2, 3].tolist() == [*EXTREMA_COLOR, 255]


def test_an_unknown_ramp_leaves_the_single_colour(qtbot):
    from dynamix.shell.canvas import EXTREMA_COLOR, Canvas, ramp_table

    assert ramp_table("no such ramp") is None
    table = ramp_table("viridis")
    assert table.shape == (256, 3) and table.dtype == np.uint8
    canvas = Canvas()
    qtbot.addWidget(canvas)
    result, _ext = _result()
    canvas.set_result(result, 0)
    canvas.set_extrema_ramp("modulus", "no such ramp", None)
    assert canvas.extrema_raster_item.image[3, 3].tolist() == [*EXTREMA_COLOR, 255]


def test_the_map_paints_the_same_colours_from_the_layers_style(qtbot):
    from dynamix.shell.canvas import ramp_table
    from tests.test_map_view import STYLE_EXT, _blocks_row, _view

    result, ext = _result()
    result["_shape"] = (40, 50)
    v = _view(qtbot)
    style = {**STYLE_EXT, "show_isolated": True, "extrema_colour": "ramp", "extrema_by": "modulus",
             "extrema_ramp": "viridis", "extrema_range": None}
    img = _blocks_row(v, result, style)[0].image
    want = _expected(result, ext, "modulus", ramp_table("viridis"))
    assert [[*map(int, img[x, y, :3]), 255] for (x, y) in want] == list(want.values())
    hidden = _blocks_row(v, result, {**style, "show_isolated": False})[0].image
    assert tuple(hidden[5, 3, :3]) == tuple(img[5, 3, :3])          # the limits are the whole scale's
    assert tuple(hidden[7, 1]) == (0, 0, 0, 0)
    img = _blocks_row(v, result, {**style, "extrema_range": (1.0, 2.0)})[0].image
    assert tuple(img[4, 3, :3]) == tuple(img[5, 3, :3])
    img = _blocks_row(v, result, {**style, "extrema_colour": "single"})[0].image
    assert tuple(img[5, 3, :3]) == (0, 255, 0)


class _Layer:
    def __init__(self, **tags):
        self.tags = {f"ui.{k}": v for k, v in tags.items()}


def test_the_layers_tags_carry_the_choice_with_defaults_for_what_is_absent_or_garbled():
    from dynamix.shell.main_window import _display_style_of

    style = _display_style_of(_Layer())
    assert (style["extrema_colour"], style["extrema_by"], style["extrema_ramp"], style["extrema_range"]) \
        == ("single", "modulus", "viridis", None)
    style = _display_style_of(_Layer(extrema_colour="ramp", extrema_by="h", extrema_ramp="magma",
                                     extrema_range="-0.5,1.25"))
    assert (style["extrema_colour"], style["extrema_by"], style["extrema_ramp"], style["extrema_range"]) \
        == ("ramp", "h", "magma", (-0.5, 1.25))
    style = _display_style_of(_Layer(extrema_colour="rainbow", extrema_by="colour", extrema_range="2,1"))
    assert (style["extrema_colour"], style["extrema_by"], style["extrema_range"]) == ("single", "modulus", None)
    assert _display_style_of(_Layer(extrema_range="a,b"))["extrema_range"] is None


@pytest.fixture
def window(qtbot, clean_registry):
    from dynamix.shell.main_window import MainWindow

    w = MainWindow()
    qtbot.addWidget(w)
    return w


def test_a_change_of_the_record_reaches_the_canvas_and_a_new_by_drops_the_old_range(qtbot, window):
    from dynamix.core.frames import LocalFrame
    from dynamix.core.rasterfield import RasterField

    values = np.random.default_rng(0).normal(size=(16, 16))
    field = RasterField(name="f", values=values, frame=LocalFrame(units="px"),
                        x_axis=np.arange(16.0), y_axis=np.arange(16.0))
    with qtbot.waitSignal(window.resolved, timeout=10000):
        window.load_field(field, "mem:f")
    assert window.canvas._extrema_ramp is None
    window._on_display_style_changed("extrema_colour", "ramp")
    assert window.layer.tags["ui.extrema_colour"] == "ramp"
    assert window.canvas._extrema_ramp == ("modulus", "viridis", None)
    window._on_display_style_changed("extrema_range", "0.5,2")
    assert window.canvas._extrema_ramp == ("modulus", "viridis", (0.5, 2.0))
    window._on_display_style_changed("extrema_by", "h")
    assert "ui.extrema_range" not in window.layer.tags
    assert window.canvas._extrema_ramp == ("h", "viridis", None)
    window._on_display_style_changed("extrema_colour", "single")
    assert window.canvas._extrema_ramp is None
