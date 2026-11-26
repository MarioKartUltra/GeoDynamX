# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The edge footprint on the Raster canvas (spec 25 §3.4): the padded extent as a dashed outline,
the padding's content faintly outside the raster, and the band the Border cut removes hatched
inside it, registered like every other overlay (pixel centres on integers, the window offset)."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtCore

from dynamix.core.frames import LocalFrame
from dynamix.core.rasterfield import RasterField
from dynamix.shell.canvas import Canvas


def _field(n=16, window=None):
    f = RasterField(name="f", values=np.arange(n * n, dtype=np.float64).reshape(n, n),
                    frame=LocalFrame(), x_axis=np.arange(float(n)), y_axis=np.arange(float(n)))
    if window:
        f.provenance["window"] = {"row_off": window[0], "col_off": window[1]}
    return f


def _footprint(n=16, pad=4, border=3, stride=1):
    v = np.arange(n * n, dtype=np.float64).reshape(n, n)[::stride, ::stride]
    q = -(-pad // stride)
    return {"edge": "reflect", "pad": pad, "shown": pad, "padded": np.pad(v, q, mode="reflect"),
            "stride": stride, "offset": -q * stride, "border": border, "band": "border_cut",
            "shape": (n, n)}


def _extent(item):
    x, y = item.getData()
    return float(np.nanmin(x)), float(np.nanmax(x)), float(np.nanmin(y)), float(np.nanmax(y))


def test_the_footprint_draws_the_outline_the_padding_and_the_band(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_field())
    canvas.set_footprint(_footprint())
    assert _extent(canvas.footprint_outline_item) == (-4.5, 19.5, -4.5, 19.5)
    image = canvas.footprint_image_item
    assert image.isVisible() and image.zValue() < canvas.image_item.zValue()
    rect = image.mapRectToView(image.boundingRect())
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == (-4.5, -4.5, 24.0, 24.0)
    shown = np.asarray(image.image)
    assert np.isnan(shown[4:-4, 4:-4]).all() and np.isfinite(shown[:4]).all()   # outside only
    band = canvas.footprint_band_item.path()
    assert band.contains(QtCore.QPointF(0.0, 8.0)) and not band.contains(QtCore.QPointF(8.0, 8.0))
    assert band.boundingRect() == QtCore.QRectF(-0.5, -0.5, 16.0, 16.0)
    canvas.clear_footprint()
    assert canvas.footprint_outline_item.getData()[0] is None or not len(
        canvas.footprint_outline_item.getData()[0])
    assert not image.isVisible() and canvas.footprint_band_item.path().isEmpty()


def test_a_windowed_field_draws_its_footprint_at_its_file_position(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_field(window=(5, 7)))
    canvas.set_footprint(_footprint())
    assert _extent(canvas.footprint_outline_item) == (7 - 4.5, 7 + 19.5, 5 - 4.5, 5 + 19.5)
    assert canvas.footprint_band_item.path().boundingRect() == QtCore.QRectF(6.5, 4.5, 16.0, 16.0)


def test_a_decimated_footprint_spans_the_padded_extent(qtbot):
    """Every second sample of the padded field, the first read 4 px before the raster: 12 drawn
    pixels of 2 px, each centred on the pixel it was read at, as a decimated raster's are."""
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_field())
    canvas.set_footprint(_footprint(stride=2))
    image = canvas.footprint_image_item
    rect = image.mapRectToView(image.boundingRect())
    assert (rect.x(), rect.width()) == (-5.0, 24.0)


def test_no_band_and_no_padding_draw_nothing_there(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_field())
    canvas.set_footprint({**_footprint(), "border": 0})
    assert canvas.footprint_band_item.path().isEmpty()
    canvas.set_footprint(None)
    assert not canvas.footprint_image_item.isVisible()


def test_an_extensions_gap_beyond_the_shown_raster_is_drawn_faintly(qtbot):
    """After an in-chain Periodic extension the footprint is the extended field's, larger than
    the dataset on the canvas: only the dataset's own pixels are left to the raster."""
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_field(16))
    canvas.set_footprint(_footprint(n=20))
    shown = np.asarray(canvas.footprint_image_item.image)           # (x, y)
    assert np.isnan(shown[4:20, 4:20]).all()
    assert np.isfinite(shown[20:24, 4:24]).all() and np.isfinite(shown[4:24, 20:24]).all()
    assert _extent(canvas.footprint_outline_item) == (-4.5, 23.5, -4.5, 23.5)


def test_an_roi_footprint_sits_on_the_roi_and_only_the_mirror_is_drawn(qtbot):
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(_field(16))
    fp = {**_footprint(n=6, pad=4, border=0), "origin": (2, 3)}          # a 6 px ROI at (2, 3)
    canvas.set_footprint(fp)
    assert _extent(canvas.footprint_outline_item) == (3 - 4.5, 3 + 5.5 + 4, 2 - 4.5, 2 + 5.5 + 4)
    shown = np.asarray(canvas.footprint_image_item.image)          # (x, y), first sample at (-1, -2)
    assert np.isfinite(shown[0]).all() and np.isfinite(shown[:, 0]).all()   # past the dataset
    assert np.isnan(shown[1:, 2:]).all()                                       # on the dataset
    rect = canvas.footprint_image_item.mapRectToView(canvas.footprint_image_item.boundingRect())
    assert (rect.x(), rect.y()) == (-1.5, -2.5)


@pytest.mark.parametrize("ramp, mode", [("viridis", "linear"), ("RdBu", "linear"),
                                        ("RdBu", "percent"), ("viridis", "histogram")])
def test_the_halo_takes_the_rasters_colour_at_the_same_value(qtbot, ramp, mode):
    """A diverging ramp or a stretch paints the raster from [0, 1] display scalars; the mirrored
    halo goes through the same mapping, so a mirrored sample is the colour of its source pixel."""
    n = 16
    values = np.arange(n * n, dtype=np.float64).reshape(n, n) - 192.0          # signed, -192..63
    field = RasterField(name="f", values=values, frame=LocalFrame(),
                        x_axis=np.arange(float(n)), y_axis=np.arange(float(n)))
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_colormap(ramp)
    canvas.set_stretch(mode)
    canvas.set_field(field)
    canvas.set_footprint({**_footprint(n=n, border=0), "padded": np.pad(values, 4, mode="reflect")})
    canvas.image_item.render()
    canvas.footprint_image_item.render()
    raster, halo = canvas.image_item.qimage, canvas.footprint_image_item.qimage
    for col in range(n):
        # The halo's first row (row -4) mirrors raster row 4; both go through one ramp's LUT,
        # so a channel differs by at most the LUT's byte rounding.
        a = np.array(raster.pixelColor(col, 4).getRgb())
        b = np.array(halo.pixelColor(col + 4, 0).getRgb())
        assert np.abs(a - b).max() <= 1, (col, a, b)


def test_a_directional_roi_footprint_outlines_the_halo_it_reads(qtbot):
    from dynamix.core.frames import LocalFrame
    from dynamix.core.rasterfield import RasterField
    from dynamix.devices.directional_scaling import DirectionalScaling
    from dynamix.model.device import validate_params
    dev = DirectionalScaling()
    params = validate_params(dev, {"wavelet": "db2", "scale_min": 2, "scale_max": 32})
    field = RasterField(name="f", values=np.zeros((256, 256)), frame=LocalFrame(),
                        x_axis=np.arange(256.0), y_axis=np.arange(256.0))
    canvas = Canvas()
    qtbot.addWidget(canvas)
    canvas.set_field(field)
    canvas.set_footprint(dev.roi_footprint(field, params, (96, 80, 64, 48), 0))
    m = dev.roi_margin(params)
    assert _extent(canvas.footprint_outline_item) == (80 - 0.5 - m, 80 + 48 - 0.5 + m,
                                                      96 - 0.5 - m, 96 + 64 - 0.5 + m)
