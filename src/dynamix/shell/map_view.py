# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Map view: the layer stack drawn in one map CRS. A raster row in the map's CRS is placed
by an affine transform from its own axes; another CRS is reprojected for display (cached per
row and result). Without a map CRS, when the bottom-most drawn raster's dataset belongs to a
sample, the Map shows that dataset's group: every row of the group draws through its placement
in the group's frame (``RowContent.place``) and every other row stays off with its reason. Each
row paints with the Raster canvas's own paint code and its layer's style. Display only --
analysis never reads what is drawn here."""
from __future__ import annotations

import dataclasses

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from dynamix.core.sample_frame import IDENTITY, apply, invert
from dynamix.geo.placement import (field_crs, image_rows, image_transform, placed_affine,
                                   reproject_for_display)
from dynamix.shell.units import _SI, _SI_NAME, in_units
from dynamix.shell.canvas import (ARROW_COLOR, Canvas, DEFAULT_COLORMAP, EXTREMA_COLOR, HCHAIN_COLOR,
                                  HCHAIN_NEG_COLOR, _arrow_segments,
                                  hline_polylines, lod_stride, nice_round_scalebar, ramp_table)
from dynamix.shell.theme import current, readable_on

#: Overlay palette of the map view: a derived dataset's outline and a reference layer's lines say
#: what they ARE, so they are RGB tuples (data identity, the canvas convention), never chrome.
DERIVED_OUTLINE_COLOR = (232, 163, 61)
REFERENCE_COLOR = (204, 204, 204)

MAX_DIM = 2048
#: The row kinds that paint a raster.
_RASTER_KINDS = ("raster", "product", "channel")
#: Ground metres in one degree along the equator (WGS84 semi-major axis).
_M_PER_DEG = np.pi * 6378137.0 / 180.0


class _Capture:
    """What ``Canvas._paint`` hands an ImageItem, kept to resample: the painted picture in
    pyqtgraph's (x, y[, channel]) orientation, its ``setImage`` keywords and its colormap."""

    def __init__(self) -> None:
        self.image, self.kw, self.cmap = None, {}, None

    def setImage(self, image, **kw) -> None:
        self.image, self.kw = image, kw

    def setColorMap(self, cmap) -> None:
        self.cmap = cmap


def _resample(image, index):
    """``image`` (pyqtgraph orientation, painted on the strided source grid) gathered through
    ``index`` (destination pixel -> flat source index, ``-1`` outside the source)."""
    src = image.transpose(1, 0, 2) if image.ndim == 3 else image.T
    flat = src.reshape(src.shape[0] * src.shape[1], -1)
    out = flat[np.where(index >= 0, index, 0)]
    outside = index < 0
    if out.dtype.kind == "f":
        out[outside] = np.nan
    elif out.shape[-1] == 4:
        out[outside, 3] = 0
    return out.transpose(1, 0, 2) if image.ndim == 3 else out[..., 0].T


@dataclasses.dataclass
class RowContent:
    kind: str
    field: object = None
    style: dict | None = None
    composite: dict | None = None
    result: dict | None = None
    scale_idx: int = 0
    grid_field: object = None
    reason: str | None = None
    #: The row's dataset placed in its sample (:class:`dynamix.geo.placement.Placed`), ``None``
    #: for a dataset in no sample.
    place: object = None


class _RowPainter:
    """One row's display state, painted with the Raster canvas's own methods."""

    _paint = Canvas._paint
    _class_rgba = Canvas._class_rgba
    _display_scalars = Canvas._display_scalars
    _centring = Canvas._centring
    _mapping_of = Canvas._mapping_of

    def __init__(self) -> None:
        self._colormap = DEFAULT_COLORMAP
        self._composite = None
        self._hillshade = (False, 315.0, 45.0, 1.0)
        self._stretch = ("linear", 2.0)
        self._bands = ("off", 0.0, 0.0, 6, 1.0)
        self._levels, self._levels_colors, self._levels_sieve = "", "", 0
        self._center, self._diverging = (0.0, "auto"), False
        self.last = None                 # (field, stride) last painted, for the figure's record

    def apply_style(self, style: dict, composite) -> None:
        from dynamix.shell.ramps import is_diverging

        self._colormap = style["colormap"]
        self._diverging = is_diverging(style["colormap"])
        self._center = (float(style.get("center", 0.0)), str(style.get("center_mode", "auto")))
        self._stretch = (style["stretch"], float(style["stretch_pct"]))
        self._bands = (style["bands"], float(style["bands_period"]), float(style["bands_phase"]),
                       int(style["bands_k"]), float(style["bands_q"]))
        self._hillshade = (bool(style["hillshade"]), float(style["sun_azimuth"]),
                           float(style["sun_altitude"]), float(style["z_factor"]))
        self._levels, self._levels_colors, self._levels_sieve = (
            style["levels"], style["levels_colors"], int(style["levels_sieve"]))
        self._composite = dict(composite) if composite else None


class MapView(QtWidgets.QWidget):
    rowClicked = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.plot = pg.PlotWidget()
        self.view = self.plot.getViewBox()
        self.view.setAspectLocked(True)
        self.readout = QtWidgets.QLabel("")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot, 1)
        layout.addWidget(self.readout)
        self._crs = None
        self._frame = None              # the first frame, when the project has no CRS
        #: The placement of the bottom-most drawn raster when the Map shows its sample's group
        #: (no map CRS and that raster placed): it names the group, its frame and y direction.
        self._group = None
        #: Each drawn dataset row of the group: (field, matrix into the group's frame, name),
        #: for the readout.
        self._placed_rows: dict = {}
        self._items: dict[str, pg.ImageItem] = {}
        self._vectors: dict[str, tuple] = {}         # extrema / chains rows
        self._painters: dict[str, _RowPainter] = {}
        self._warp_cache: dict = {}
        self._reasons: dict[str, str] = {}
        self._chain_rows: dict = {}
        #: What each row last drew: a row whose content and style did not move is not redrawn
        #: (a live preview updates the selected layer's rows on every tick).
        self._drawn: dict = {}
        #: Ground metres per map unit: None for degrees (latitude-dependent), a number for a
        #: linear CRS or frame, 0.0 for pixel axes (no ground distance).
        self._unit_metres = 1.0
        self._selected_row = None
        self._fallback_row = None
        self._overlay_items: list = []
        #: ``blocks`` True draws an extrema row as the Raster tab does, a pixel per maximum in
        #: the layer's colours with the layer's arrows; False joins each chain into a polyline.
        #: ``colour`` is each maximum's own colour: ``"layer"`` the layer's Maxima colour (the
        #: negative colour where the Sign knob marked it), ``"modulus"`` a viridis ramp over
        #: ``mode`` and ``q``, ``"flat"`` white. ``ticks`` adds xsmurf's tick from every maximum.
        self.extrema_style = {"blocks": True, "colour": "layer", "mode": "linear", "q": 1.0,
                              "subpixel": False, "ticks": False, "heads": False}
        self.plot.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self.plot.scene().sigMouseClicked.connect(self._on_clicked)
        from dynamix.shell.wavelet_bar import DraggableScaleBar, WaveletBar

        self.scale_bar = DraggableScaleBar(size=1000, suffix="m")
        #: Ground metres of one pixel of the selected layer (set_pixel_metres), for the bar's
        #: "px" choice; None when it has no ground scale.
        self._pixel_metres = None
        self.scale_bar.setParentItem(self.view)
        self.scale_bar.anchor((1, 1), (1, 1), offset=(-20, -20))
        self.view.sigRangeChanged.connect(self._update_scale_bar)
        #: The wavelet scale bar of the selected layer (set_wavelet_profile), above the
        #: distance bar.
        self.wavelet_bar = WaveletBar(offset=(-110.0, -60.0))
        self.wavelet_bar.setParentItem(self.view)
        self.apply_theme_roles()

    def apply_theme_roles(self) -> None:
        """Wear the theme the application wears now (:func:`dynamix.shell.theme.current`): the
        surround behind the layers, the axes in the inks, the distance bar while its style still
        carries the default, and the pens drawn in a role (the excluded chains, the picked ones),
        each keeping its width and style. The window calls this after ``apply_theme`` on a
        Settings ▸ Theme pick and on a watched-file reload. The data colours never move."""
        t = current()
        self.plot.setBackground(t.surround)
        for side in ("left", "bottom", "right", "top"):
            axis = self.plot.getAxis(side)
            axis.setPen(readable_on(t.surround, t.ink_muted))
            axis.setTextPen(readable_on(t.surround, t.ink))
        self.scale_bar.set_style({})
        for items in self._vectors.values():
            for item in items:
                role = getattr(item, "theme_role", None)
                if role:
                    pen = pg.mkPen(item.opts["pen"])
                    pen.setColor(pg.mkColor(getattr(t, role)))
                    item.setPen(pen)

    def set_map_crs(self, crs) -> None:
        self._crs = str(crs) if crs else None
        self._group = None
        self._warp_cache.clear()
        self._drawn.clear()
        if self._crs is not None:
            from rasterio.crs import CRS

            try:
                crs_obj = CRS.from_user_input(self._crs)
                self._unit_metres = (None if crs_obj.is_geographic
                                     else float(crs_obj.linear_units_factor[1] or 1.0))
            except Exception:                                        # noqa: BLE001
                self._unit_metres = 1.0       # a CRS PROJ cannot read: the bar reads map units
        self._update_scale_bar()

    def _frame_unit_metres(self, frame):
        """Ground metres per unit of a frame placed without a map CRS."""
        from dynamix.core.frames import GeographicFrame

        if isinstance(frame, GeographicFrame):
            return None
        units = str(getattr(frame, "units", "") or "").lower()
        if units in _SI:                     # nm, µm (either mu), mm, cm, m, km: an SEM map's microns
            return _SI[units]
        if units in ("metre", "metres", "meter", "meters"):
            return 1.0
        if units in ("km", "kilometre", "kilometres", "kilometer", "kilometers"):
            return 1000.0
        if units in ("ft", "foot", "feet"):
            return 0.3048
        if units in ("us-ft", "us_survey_foot", "ftus"):
            return 1200.0 / 3937.0
        return 0.0

    def _native_unit(self) -> str:
        """What the bar's "native" choice reads on this map: a CRS-less frame's own SI unit (an
        SEM map's microns), the map's metres otherwise."""
        units = str(getattr(self._frame, "units", "") or "").lower() if self._crs is None else ""
        return _SI_NAME.get(units, units) if units in _SI else "native"

    def set_pixel_metres(self, metres) -> None:
        """Ground metres of one pixel of the selected layer, or None (no ground scale)."""
        self._pixel_metres = float(metres) if metres else None
        self._update_scale_bar()

    def _update_scale_bar(self, *_args) -> None:
        """A bar a round ground distance long, about a quarter of the view: degrees convert at
        the view centre's latitude (along a parallel); pixel axes read pixels. The units menu
        picks the reading: an SI unit, "px" (the selected layer's pixels at its ground pixel
        size) or "native" (the map's own unit, degrees on a geographic map)."""
        (x0, x1), (y0, y1) = self.view.viewRange()
        width = x1 - x0
        if not width > 0:
            return
        choice = self.scale_bar.style()["units"]
        per_unit = self._unit_metres
        if per_unit is None:
            if choice == "native":
                label, size = nice_round_scalebar(width)
                self.scale_bar.size = size
                self.scale_bar.text.setText(f"{label}°")
                self.scale_bar.updateBar()
                return
            lat = float(np.clip((y0 + y1) / 2.0, -89.0, 89.0))
            per_unit = _M_PER_DEG * np.cos(np.radians(lat))
        if per_unit and per_unit > 0 and choice == "px" and self._pixel_metres:
            label, count = nice_round_scalebar(width * per_unit / self._pixel_metres)
            size = count * self._pixel_metres / per_unit
            text = f"{label} px"
        elif per_unit and per_unit > 0:
            _label, metres = nice_round_scalebar(width * per_unit)
            size = metres / per_unit
            value, unit = in_units(metres, "m", self._native_unit() if choice == "native" else choice)
            text = f"{value:g} {unit}"
        else:
            label, size = nice_round_scalebar(width)
            text = f"{label} px"
        self.scale_bar.size = size
        self.scale_bar.text.setText(text)
        self.scale_bar.updateBar()

    def set_wavelet_profile(self, profile, label: str, dx_data: float = 1.0) -> None:
        """The wavelet scale bar: ``profile`` of the selected layer's shown level with its
        label; ``dx_data`` the layer's map units per image pixel; ``None`` hides it."""
        self.wavelet_bar.set_profile(profile, label, dx_data)

    def reasons(self) -> dict:
        return dict(self._reasons)

    def item_rect(self, row_id) -> QtCore.QRectF:
        item = self._items[row_id]
        return item.mapRectToView(item.boundingRect())

    def show_stack(self, drawn, content_of) -> dict:
        """Redraw every row of ``drawn`` (bottom first ``(row, visible, opacity)``) from
        ``content_of(row_id) -> RowContent``; returns ``{row_id: reason}`` for rows not drawn."""
        keep = {row.id for row, _v, _o in drawn}
        for rid in [r for r in self._items if r not in keep]:
            self.view.removeItem(self._items.pop(rid))
            self._drawn.pop(rid, None)
            self._warp_cache.pop(rid, None)
            self._painters.pop(rid, None)
        for rid in [r for r in self._vectors if r not in keep]:
            for item in self._vectors.pop(rid):
                self.view.removeItem(item)
            self._drawn.pop(rid, None)
            self._chain_rows.pop(rid, None)
        self._placed_rows = {r: v for r, v in self._placed_rows.items() if r in keep}
        self._reasons = {}
        self._frame = None
        rows = [(row, content_of(row.id), opacity if visible else 0.0)
                for row, visible, opacity in drawn]
        self._group = self._shown_group(rows)
        if self._group is not None:
            # The group reads in its display member's frame: its unit and its y direction.
            self._frame = self._group.frame
            self.view.invertY(self._group.y_down)
        for z, (row, content, opacity) in enumerate(rows):
            self.update_row(row.id, content, opacity=opacity, z=z)
        if self._crs is None:
            self._unit_metres = (self._frame_unit_metres(self._frame) if self._frame is not None
                                 else 1.0)
            self._update_scale_bar()
        return self.reasons()

    def _shown_group(self, rows):
        """The placement of the bottom-most raster that draws, when the Map has no CRS and that
        raster's dataset is in a sample: the Map then shows its group; ``None`` otherwise."""
        if self._crs is not None:
            return None
        for _row, content, opacity in rows:
            if opacity == 0.0 or content is None or content.reason or \
                    content.kind not in _RASTER_KINDS:
                continue
            field = content.field
            if getattr(field, "x_axis", None) is None or getattr(field, "y_axis", None) is None:
                continue
            return content.place
        return None

    def _group_reason(self, place) -> "str | None":
        """Why a row with ``place`` stays off the shown group; ``None`` when it belongs."""
        group = self._group
        if place is None:
            return f"not placed in {group.sample_name or group.sample}"
        if place.sample != group.sample:
            return "another sample"
        if place.group != group.group:
            if place.aside:
                return f"placement set aside: {place.aside}"
            return f"not tied to {group.label}"
        return None

    def shows(self, place) -> bool:
        """Whether the Map shows a sample's group and ``place`` draws in it."""
        return self._group is not None and self._group_reason(place) is None

    def _row_matrix(self, content):
        """The placement a row draws through: its ``place`` while the Map shows a group,
        ``None`` (its own axes) otherwise."""
        if self._group is None or content is None or content.place is None:
            return None
        return content.place.matrix

    @staticmethod
    def _matrix_key(matrix) -> str:
        return "" if matrix is None else repr(tuple(float(v) for v in matrix))

    def _unchanged(self, row_id, signature, items) -> bool:
        """Whether ``row_id`` already draws ``signature`` (objects compared by identity, the
        rest by value); ``items`` then only take the new opacity and order."""
        previous = self._drawn.get(row_id)
        if previous is None or len(previous) != len(signature) or not items:
            return False
        return all((a == b) if isinstance(a, (str, int, float, type(None))) else (a is b)
                   for a, b in zip(previous, signature))

    def _settle(self, items, opacity, z) -> None:
        for it in items:
            it.setOpacity(opacity)
            if z is not None:
                it.setZValue(z)
            it.setVisible(True)

    def update_row(self, row_id, content, opacity: float = 1.0, z=None) -> None:
        self._reasons.pop(row_id, None)
        if opacity == 0.0:                   # hidden in the stack: not drawn, nothing to explain
            self._hide(row_id, None)
            return
        if content is None or content.reason:
            self._hide(row_id, content.reason if content is not None else "no content")
            return
        if self._group is not None:
            reason = self._group_reason(content.place)
            if reason:
                self._hide(row_id, reason)
                return
        if content.kind in _RASTER_KINDS:
            self._draw_raster(row_id, content, opacity, z)
        elif content.kind == "outline":
            self._draw_outline(row_id, content, opacity, z)
        elif content.result.get("_roi_axes") is None and \
                getattr(content.grid_field, "x_axis", None) is None:
            self._hide(row_id, "no coordinates")          # a bare array places nowhere
        elif content.kind == "extrema":
            self._draw_extrema(row_id, content, opacity, z)
        elif content.kind == "chains":
            self._draw_chains(row_id, content, opacity, z)

    def display_mappings(self) -> list:
        """The rows on show that paint a raster, each with the mapping from values to colours
        that painted it (:meth:`Canvas._mapping_of`), top row last, for the figure's record."""
        rows = []
        for row_id, painter in self._painters.items():
            item = self._items.get(row_id)
            if item is None or not item.isVisible() or painter.last is None:
                continue
            field, s = painter.last
            values = np.asarray(getattr(field, "values", field), dtype=np.float64)
            if values.ndim == 3:
                values = values[..., 0]
            rows.append({"row": row_id, "opacity": float(item.opacity()), "z": float(item.zValue()),
                         **painter._mapping_of(values[::s, ::s], item.getLevels())})
        rows.sort(key=lambda r: r["z"])
        return rows

    def set_row_opacity(self, row_id, opacity: float) -> None:
        """Fade a drawn row's items to ``opacity`` (a layer-stack slider tick)."""
        for item in (self._items.get(row_id), *self._vectors.get(row_id, ())):
            if item is not None:
                item.setOpacity(opacity)

    def _hide(self, row_id, reason) -> None:
        if reason:
            self._reasons[row_id] = reason
        self._placed_rows.pop(row_id, None)
        for item in (self._items.get(row_id), *self._vectors.get(row_id, ())):
            if item is not None:
                item.setVisible(False)

    def _placeable(self, field):
        """``(mode, reason)``: ``"affine"``, ``"warp"`` or ``None`` with the reason."""
        if getattr(field, "x_axis", None) is None or getattr(field, "y_axis", None) is None:
            return None, "no coordinates"                  # a bare array places nowhere
        crs = field_crs(field)
        if self._crs is None:
            if self._group is not None:
                return "affine", None        # the group rule admitted it (update_row)
            frame = getattr(field, "frame", None)
            if self._frame is None:
                self._frame = frame
                return "affine", None
            from dynamix.geo.placement import same_frame_family

            return ("affine", None) if same_frame_family(frame, self._frame) \
                else (None, "different frame")
        if crs is None:
            return None, "no CRS"
        return ("affine", None) if crs == self._crs else ("warp", None)

    def _warp_map(self, raw, field, s):
        """Where each pixel of the Map's picture of ``field`` reads in its values decimated by
        ``s``: the flat source index per destination pixel (``-1`` outside), and the picture's
        transform. One reprojection per row and array; the painted picture is gathered
        through it, so composite, hillshade and levels draw as the affine path draws them."""
        ny, nx = np.shape(raw)[:2]
        shape = ((ny + s - 1) // s, (nx + s - 1) // s)
        index = np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape)
        warped, xform = reproject_for_display(index, field, self._crs, s=s, max_dim=MAX_DIM)
        return np.where(np.isfinite(warped), warped, -1).astype(np.intp), xform

    def _draw_raster(self, row_id, content, opacity, z) -> None:
        field = content.field
        mode, reason = self._placeable(field)
        if mode is None:
            self._hide(row_id, reason)
            return
        from dynamix.geo.placement import image_convention

        matrix = self._row_matrix(content)
        if self._group is None:
            # A plain image or an EBSD scan keeps row 0 as its top with a y axis that grows down
            # the rows: this y-up view then draws the rows downward by inverting its axis, as the
            # Raster tab does, so the picture and its maxima agree between the tabs. A
            # georeferenced field keeps the map's y direction. A shown group takes its display
            # member's direction (show_stack).
            self.view.invertY(self._crs is None and image_convention(field))
        if matrix is not None and content.kind == "raster":
            self._placed_rows[row_id] = (field, matrix, content.place.dataset)
        else:
            self._placed_rows.pop(row_id, None)
        signature = (field, repr(sorted((content.style or {}).items())),
                     repr(sorted((content.composite or {}).items())), self._crs,
                     self._matrix_key(matrix))
        if self._unchanged(row_id, signature, [self._items.get(row_id)]):
            self._settle([self._items[row_id]], opacity, z)
            return
        item = self._items.get(row_id)
        if item is None:
            item = self._items[row_id] = pg.ImageItem()
            self.view.addItem(item)
        painter = self._painters.setdefault(row_id, _RowPainter())
        painter.apply_style(content.style, content.composite)
        if matrix is not None:
            # A placed image paints its image rows only: the info strip its file keeps under
            # the image is not part of the scene, and the stride is taken on what remains.
            rows = image_rows(field)
            if rows < np.shape(field.values)[0]:
                field = dataclasses.replace(field, values=np.asarray(field.values)[:rows],
                                            y_axis=np.asarray(field.y_axis)[:rows])
        raw = getattr(field, "values", field)
        s = lod_stride(np.shape(raw)[:2], MAX_DIM)
        painter.last = (field, s)
        if mode == "affine":
            painter._paint(item, field, s)
            x0, y0, sx, sy = image_transform(field, s)
        else:
            cached = self._warp_cache.get(row_id)
            if cached is None or cached[0] is not raw or cached[1] != self._crs:
                try:
                    cached = (raw, self._crs, *self._warp_map(raw, field, s))
                except Exception as exc:                             # noqa: BLE001
                    self._hide(row_id, f"reprojection failed: {exc}")
                    return
                self._warp_cache[row_id] = cached
            _raw, _crs, index, (x0, y0, sx, sy) = cached
            capture = _Capture()
            painter._paint(capture, field, s)      # on its own grid, as the affine path paints
            item.setImage(_resample(capture.image, index), **capture.kw)
            if capture.cmap is not None:
                item.setColorMap(capture.cmap)
        item.setTransform(QtGui.QTransform(*placed_affine(matrix or IDENTITY, x0, y0, sx, sy)))
        self._drawn[row_id] = signature
        self._settle([item], opacity, z)

    # -- extrema and chains -------------------------------------------------------------------
    def _grid(self, content):
        from dynamix.core.derivative import result_grid

        _frame, x_axis, y_axis = result_grid(content.result, content.grid_field)
        return x_axis, y_axis

    def _extrema_items(self, row_id, image_mode):
        """An extrema row's (blocks, ticks, arrows): blocks an image or a scatter, rebuilt
        when the row changes between the two."""
        want = pg.ImageItem if image_mode else pg.ScatterPlotItem
        items = self._vectors.get(row_id)
        if items is not None and not isinstance(items[0], want):
            for it in items:
                self.view.removeItem(it)
            items = None
        if items is None:
            items = (want(), pg.PlotDataItem(connect="pairs"), pg.PlotDataItem(connect="pairs"))
            for it in items:
                self.view.addItem(it)
            self._vectors[row_id] = items
        return items

    def _maxima_rgb(self, result, ext, s, shown, style) -> np.ndarray:
        """Each shown maximum's colour, ``(n, 3)`` uint8: the layer's through the one painter
        (:func:`~dynamix.geo.extrema_draw.maxima_rgb`: its single and negative colours or its
        ramp, a group over either). ``extrema_style["colour"]`` can ask for white or a viridis
        ramp of the modulus under the groups instead."""
        from dynamix.geo.extrema_draw import (colour_index, line_scale, maxima_rgb, maxima_scalars,
                                              modulus_scalars, paint_rgb)

        st, lines, k = self.extrema_style, result.get("chains"), line_scale(result, s)
        if st["colour"] == "layer":
            lut = scalars = None
            if style.get("extrema_colour") == "ramp":
                lut = ramp_table(style.get("extrema_ramp", "viridis"))
                scalars = maxima_scalars(result, ext, s, style.get("extrema_by", "modulus"))
            return maxima_rgb(
                ext, lines, k, colour=pg.mkColor(style.get("color_extrema", EXTREMA_COLOR)).getRgb()[:3],
                negative=pg.mkColor(style.get("color_hchain_neg", HCHAIN_NEG_COLOR)).getRgb()[:3],
                lut=lut, scalars=scalars, limits=style.get("extrema_range"), shown=shown)
        if st["colour"] == "flat":
            base = np.full((int(shown.sum()), 3), 255, dtype=np.uint8)
        else:
            mod = np.asarray(ext.get("mod", np.ones(len(shown))))[shown]
            lut = pg.colormap.get("viridis").getLookupTable(nPts=256)[:, :3]
            base = np.asarray(lut, dtype=np.uint8)[colour_index(modulus_scalars(mod, st["mode"], st["q"]))]
        return paint_rgb(base, lines, k, np.asarray(ext["x"])[shown], np.asarray(ext["y"])[shown], ext=ext)

    @staticmethod
    def _extrema_image(rgb, cols, rows, nx, ny) -> np.ndarray:
        """``(nx, ny, 4)`` RGBA, indexed (column, row): each maximum lights its own cell in
        its colour ``rgb``."""
        img = np.zeros((nx, ny, 4), dtype=np.uint8)
        ci = np.clip(np.rint(cols).astype(np.intp), 0, nx - 1)
        ri = np.clip(np.rint(rows).astype(np.intp), 0, ny - 1)
        img[ci, ri, :3] = rgb
        img[ci, ri, 3] = 255
        return img

    def _vector_items(self, row_id, n):
        items = self._vectors.get(row_id)
        if items is None:
            items = tuple(pg.ScatterPlotItem() if i == 0 else pg.PlotDataItem(connect="pairs")
                          for i in range(n))
            for it in items:
                self.view.addItem(it)
            self._vectors[row_id] = items
        return items

    def _to_map(self, field, x, y, matrix=None):
        """Grid coordinates of ``field`` -> map coordinates (reprojected points when the CRS
        differs from the map's), then through the row's placement ``matrix`` when it has one."""
        crs = field_crs(field)
        if self._crs is None or crs is None or crs == self._crs:
            tx, ty = np.asarray(x), np.asarray(y)
        else:
            from rasterio.warp import transform

            tx, ty = transform(crs, self._crs, list(np.asarray(x)), list(np.asarray(y)))
            tx, ty = np.asarray(tx), np.asarray(ty)
        if matrix is None:
            return tx, ty
        mx, my = apply(matrix, tx, ty)
        return np.asarray(mx), np.asarray(my)

    def _line_items(self, row_id):
        """An extrema row's (chains, isolated dots, arrows), rebuilt when the row changes
        from the blocks drawing."""
        items = self._vectors.get(row_id)
        if items is not None and not (len(items) == 3 and isinstance(items[0], pg.PlotDataItem)):
            for it in items:
                self.view.removeItem(it)
            items = None
        if items is None:
            items = (pg.PlotDataItem(connect="finite"), pg.ScatterPlotItem(pxMode=True),
                     pg.PlotDataItem(connect="pairs", pen=pg.mkPen(ARROW_COLOR, width=1.2)))
            for it in items:
                self.view.addItem(it)
            self._vectors[row_id] = items
        return items

    def _to_map_nan(self, field, x, y, matrix=None):
        """:meth:`_to_map` for NaN-separated polylines: the separators stay NaN."""
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.all():
            return self._to_map(field, x, y, matrix)
        mx, my = np.full(x.shape, np.nan), np.full(y.shape, np.nan)
        if ok.any():
            mx[ok], my[ok] = self._to_map(field, x[ok], y[ok], matrix)
        return mx, my

    def _draw_extrema(self, row_id, content, opacity, z) -> None:
        """An extrema row as the Raster tab draws it: every chain a polyline in the layer's
        chain colour, isolated maxima as dots, and arrows along the argument at the WTMMM
        (or at every maximum, or none: the layer's own arrow mode)."""
        from dynamix.geo.extrema_draw import to_axes

        result, s = content.result, content.scale_idx
        levels = result.get("extrema") or []
        if not levels:
            self._hide(row_id, "no chains")
            return
        if self.extrema_style.get("blocks"):
            self._draw_extrema_blocks(row_id, content, opacity, z)
            return
        ext = levels[min(s, len(levels) - 1)]
        style = content.style or {}
        mode = style.get("arrows", "wtmmm")
        matrix = self._row_matrix(content)
        signature = (ext, int(s), content.grid_field, result.get("_roi_axes"), mode,
                     repr(sorted(style.items())), self._crs, self._matrix_key(matrix))
        items = self._line_items(row_id)
        show_isolated = bool(style.get("show_isolated", False))
        if self._unchanged(row_id, signature, list(items)):
            self._settle(items, opacity, z)
            items[1].setVisible(show_isolated)
            return
        lines, dots, arrows = items
        x_axis, y_axis = self._grid(content)
        shape = tuple(result.get("_shape") or (len(y_axis), len(x_axis)))[:2]
        hx, hy = hline_polylines(ext, shape)
        lines.setData(*self._to_map_nan(content.grid_field, *to_axes(hx, hy, x_axis, y_axis),
                                        matrix),
                      pen=pg.mkPen(style.get("color_hchain", HCHAIN_COLOR),
                                   width=float(style.get("line_width", 1.0))))
        n = len(ext["x"])
        iso = np.asarray(ext.get("line_id", np.full(n, -1))) == -1
        cx = np.asarray(ext.get("x_sub", ext["x"]), dtype=np.float64)[iso]
        cy = np.asarray(ext.get("y_sub", ext["y"]), dtype=np.float64)[iso]
        dx, dy = self._to_map(content.grid_field, *to_axes(cx, cy, x_axis, y_axis), matrix)
        dots.setData(x=dx, y=dy, pen=None, size=float(style.get("point_size", 3.0)),
                     brush=pg.mkBrush(style.get("color_extrema", EXTREMA_COLOR)))
        ax, ay = self._arrow_xy(result, ext, s, mode, x_axis, y_axis, content.grid_field,
                                matrix)
        arrows.setPen(pg.mkPen(style.get("color_arrows", ARROW_COLOR), width=1.2))
        arrows.setData(ax, ay)
        self._settle(items, opacity, z)
        dots.setVisible(show_isolated)                   # isolated maxima: the Display toggle
        self._drawn[row_id] = signature

    def _arrow_xy(self, result, ext, s, mode, x_axis, y_axis, grid_field, matrix=None):
        """Map coordinates of the argument arrows at the WTMMM (``mode`` ``"wtmmm"``) or at
        every maximum (``"all"``): the Raster tab's own length law, half the scale (capped)
        at full strength down to 30 % for the weakest modulus. An arrow is a segment whose two
        ends go through the row's placement ``matrix``."""
        from dynamix.core.anisotropy import wtmmm_by_scale
        from dynamix.geo.extrema_draw import to_axes

        if mode == "off":
            return [], []
        pts = wtmmm_by_scale([ext])[0] if mode == "wtmmm" else ext
        px = np.asarray(pts.get("x_sub", pts["x"]), dtype=np.float64)
        py = np.asarray(pts.get("y_sub", pts["y"]), dtype=np.float64)
        if px.size == 0:
            return [], []
        arg = np.asarray(pts.get("arg", np.zeros(px.size)), dtype=np.float64)
        mod = np.asarray(pts.get("mod", np.ones(px.size)), dtype=np.float64)
        scales = result.get("scales")
        a_idx = int(result.get("_scale_idx", s))
        a = (float(np.asarray(scales)[a_idx])
             if scales is not None and 0 <= a_idx < len(scales) else 4.0)
        ref = float(np.nanpercentile(mod, 95)) if mod.size else 1.0
        base = float(np.clip(0.5 * a, 1.5, 12.0))
        lengths = base * (0.3 + 0.7 * np.clip(mod / (ref if ref > 0 else 1.0), 0.0, 1.0))
        xs, ys = _arrow_segments(px, py, arg, lengths)
        return self._to_map(grid_field, *to_axes(xs, ys, x_axis, y_axis), matrix)

    def _draw_extrema_blocks(self, row_id, content, opacity, z) -> None:
        """The raster drawing, as the Raster tab's: every maximum on a chain its own block in
        the layer's colours (the isolated ones under the layer's toggle), a group's colour over
        its chain, and arrows along the argument at the WTMMM, at every maximum or nowhere by
        the layer's arrow mode. ``extrema_style`` can ask for a modulus ramp and xsmurf's tick
        from every maximum instead."""
        from dynamix.geo.extrema_draw import block_positions, tick_ends, to_axes

        result, s = content.result, content.scale_idx
        levels = result.get("extrema") or []
        ext = levels[min(s, len(levels) - 1)]
        st, style = self.extrema_style, content.style or {}
        mode = style.get("arrows", "wtmmm")
        matrix = self._row_matrix(content)
        # The extrema and the lines themselves, not the result dict around them: a lazy output
        # landing hands over a copy of the result with the same ones, a regrouping new lines.
        signature = (ext, int(s), content.grid_field, result.get("_roi_axes"),
                     result.get("chains"), repr(sorted(st.items())),
                     repr(sorted(style.items())), self._crs, self._matrix_key(matrix))
        if self._unchanged(row_id, signature, list(self._vectors.get(row_id, ()))):
            blocks, ticks, arrows = self._vectors[row_id]
            self._settle([blocks, arrows], opacity, z)
            ticks.setOpacity(opacity)
            if z is not None:
                ticks.setZValue(z)
            ticks.setVisible(bool(st["ticks"] and "arg" in ext))
            return
        cols, rows = block_positions(ext, subpixel=st["subpixel"])
        shown = np.ones(len(cols), dtype=bool)
        if not style.get("show_isolated", False) and "line_id" in ext:
            shown = np.asarray(ext["line_id"]) != -1
        cols, rows = cols[shown], rows[shown]
        x_axis, y_axis = self._grid(content)
        bx, by = self._to_map(content.grid_field, *to_axes(cols, rows, x_axis, y_axis), matrix)
        rgb = self._maxima_rgb(result, ext, s, shown, style)
        # On its own grid in the map's CRS the maxima are one image, a pixel per maximum, as
        # the Raster tab draws them: a single texture to pan. Subpixel placement, or a grid
        # the Map reprojects, keeps one square per maximum.
        image_mode = (not st["subpixel"] and len(x_axis) > 1 and len(y_axis) > 1
                      and (self._crs is None
                           or field_crs(content.grid_field) in (None, self._crs)))
        blocks, ticks, arrows = self._extrema_items(row_id, image_mode)
        if image_mode:
            blocks.setImage(self._extrema_image(rgb, cols, rows, len(x_axis), len(y_axis)),
                            autoLevels=False)
            dx = (float(x_axis[-1]) - float(x_axis[0])) / (len(x_axis) - 1)
            dy = (float(y_axis[-1]) - float(y_axis[0])) / (len(y_axis) - 1)
            blocks.setTransform(QtGui.QTransform(*placed_affine(
                matrix or IDENTITY, float(x_axis[0]) - 0.5 * dx, float(y_axis[0]) - 0.5 * dy,
                dx, dy)))
        else:
            own = {}                                 # one brush per colour, shared by its points
            brushes = [own.setdefault(key, pg.mkBrush(*key))
                       for key in map(tuple, rgb.tolist())]
            pixel = abs(float(x_axis[1] - x_axis[0])) if len(x_axis) > 1 else 1.0
            if matrix is not None:                   # a square of the placed pixel's area
                pixel *= content.place.stretch
            blocks.setData(x=bx, y=by, symbol="s", size=pixel, pxMode=False, pen=None,
                           brush=brushes)
        if st["ticks"] and "arg" in ext and len(cols):
            mod = np.asarray(ext.get("mod", np.ones(len(shown))))[shown]
            c1, r1 = tick_ends(cols, rows, np.asarray(ext["arg"])[shown], mod,
                               float(np.max(np.abs(mod))))
            ex, ey = self._to_map(content.grid_field, *to_axes(c1, r1, x_axis, y_axis), matrix)
            ticks.setData(np.column_stack([bx, ex]).ravel(), np.column_stack([by, ey]).ravel())
            ticks.setVisible(True)
        else:
            ticks.setVisible(False)
        arrows.setPen(pg.mkPen(style.get("color_arrows", ARROW_COLOR), width=1.2))
        arrows.setData(*self._arrow_xy(result, ext, s, mode if "arg" in ext else "off",
                                       x_axis, y_axis, content.grid_field, matrix))
        for it in (blocks, ticks, arrows):
            it.setOpacity(opacity)
            if z is not None:
                it.setZValue(z)
        blocks.setVisible(True)
        arrows.setVisible(True)
        self._drawn[row_id] = signature

    def _draw_outline(self, row_id, content, opacity, z) -> None:
        """An ROI's outline row: its box (``content.result["roi"] = (row, col, h, w)`` in the
        pixels of ``content.field``'s axes) on the pixel edges, dashed."""
        from dynamix.geo.extrema_draw import to_axes

        r, c, h, w = content.result["roi"]
        field = content.field
        cols = np.array([c, c + w, c + w, c, c]) - 0.5
        rows = np.array([r, r, r + h, r + h, r]) - 0.5
        x, y = self._to_map(field, *to_axes(cols, rows, field.x_axis, field.y_axis),
                            self._row_matrix(content))
        items = self._vectors.get(row_id)
        if items is None:
            items = (pg.PlotDataItem(pen=pg.mkPen(DERIVED_OUTLINE_COLOR, style=QtCore.Qt.DashLine)),)
            self.view.addItem(items[0])
            self._vectors[row_id] = items
        items[0].setData(x, y)
        items[0].setOpacity(opacity)
        if z is not None:
            items[0].setZValue(z)
        items[0].setVisible(True)

    def _trail_xy(self, content, chains):
        from dynamix.geo.extrema_draw import to_axes

        x_axis, y_axis = self._grid(content)
        xs, ys = [], []
        for chain in chains:
            cx, cy = to_axes(np.asarray(chain["x"], float), np.asarray(chain["y"], float),
                             x_axis, y_axis)
            xs.extend([*cx, np.nan])
            ys.extend([*cy, np.nan])
        return self._to_map(content.grid_field, np.asarray(xs), np.asarray(ys),
                            self._row_matrix(content))

    def _draw_chains(self, row_id, content, opacity, z) -> None:
        """Chains as trails across scales; excluded chains dashed (the Raster tab's ghosts,
        gated by ``_show_ghosts``); a third item holds the picked chains (``set_highlight``)."""
        items = self._vectors.get(row_id)
        if items is None:
            items = (pg.PlotDataItem(connect="finite"),
                     pg.PlotDataItem(connect="finite",
                                     pen=pg.mkPen(current().ink_muted, style=QtCore.Qt.DashLine)),
                     pg.PlotDataItem(connect="finite", pen=pg.mkPen(current().selection_accent, width=2)))
            items[1].theme_role, items[2].theme_role = "ink_muted", "selection_accent"
            for it in items:
                self.view.addItem(it)
            self._vectors[row_id] = items
        trail, ghosts, picked = items
        result = content.result
        signature = (result.get("chains"), result.get("chains_excluded"), content.grid_field,
                     result.get("_roi_axes"), bool(result.get("_show_ghosts", True)), self._crs,
                     self._matrix_key(self._row_matrix(content)))
        if self._unchanged(row_id, signature, [trail]):
            self._settle([trail], opacity, z)
            for it in (ghosts, picked):
                it.setOpacity(opacity)
                if z is not None:
                    it.setZValue(z)
            ghosts.setVisible(bool(result.get("chains_excluded"))
                              and result.get("_show_ghosts", True))
            return
        self._chain_rows[row_id] = (content, result.get("chains") or [])
        trail.setData(*self._trail_xy(content, result.get("chains") or []))
        excluded = result.get("chains_excluded") or []
        if excluded and result.get("_show_ghosts", True):
            ghosts.setData(*self._trail_xy(content, excluded))
            ghosts.setVisible(True)
        else:
            ghosts.setVisible(False)
        picked.setVisible(False)
        for it in items:
            it.setOpacity(opacity)
            if z is not None:
                it.setZValue(z)
        trail.setVisible(True)
        self._drawn[row_id] = signature

    def set_highlight(self, row_id, chain_indices) -> None:
        """Draw the chains at ``chain_indices`` of a chains row in the highlight colour (the
        Raster tab's picked chains); ``None`` or empty clears it."""
        items = self._vectors.get(row_id)
        if items is None or len(items) < 3:
            return
        content, chains = self._chain_rows.get(row_id, (None, []))
        picked = items[2]
        if not chain_indices or content is None:
            picked.setVisible(False)
            return
        picked.setData(*self._trail_xy(content, [chains[i] for i in chain_indices
                                                 if 0 <= i < len(chains)]))
        picked.setVisible(True)

    # -- interaction --------------------------------------------------------------------------
    def set_selected_row(self, row_id, fallback=None) -> None:
        """The row the readout reads: ``row_id`` when it is drawn, else ``fallback`` (a
        layer's dataset row, for a layer with no product row)."""
        self._selected_row = row_id
        self._fallback_row = fallback

    def _row_at(self, x, y):
        """The topmost visible raster row whose image covers map point ``(x, y)``: the point is
        mapped into each item and tested against its image, so a turned image's bounding box
        does not catch a click beside it."""
        point = QtCore.QPointF(x, y)
        hits = [(item.zValue(), rid) for rid, item in self._items.items()
                if item.isVisible() and item.image is not None
                and item.boundingRect().contains(item.mapFromView(point))]
        return max(hits)[1] if hits else None

    def _placed_readings(self, x, y) -> list:
        """Each drawn dataset of the shown group whose image rows hold map point ``(x, y)``,
        topmost first: its name, its FILE column and row there and its value at the nearest
        stored sample (a display picture's marked)."""
        from dynamix.geo.placement import file_pixel_at
        from dynamix.roi.picture import display_stride

        readings = []
        drawn = [(-item.zValue(), rid) for rid, item in self._items.items()
                 if rid in self._placed_rows and item.isVisible()]
        for _z, rid in sorted(drawn):
            field, matrix, name = self._placed_rows[rid]
            fx, fy = apply(invert(matrix), x, y)
            xa = np.asarray(field.x_axis, dtype=np.float64)
            ya = np.asarray(field.y_axis, dtype=np.float64)
            j = (fx - xa[0]) / (xa[1] - xa[0]) if xa.size > 1 else 0.0
            i = (fy - ya[0]) / (ya[1] - ya[0]) if ya.size > 1 else 0.0
            if not (-0.5 <= j < xa.size - 0.5 and -0.5 <= i < image_rows(field) - 0.5):
                continue
            values = np.asarray(field.values)[int(np.floor(i + 0.5)), int(np.floor(j + 0.5))]
            value = (f"{float(values):.6g}" if np.ndim(values) == 0
                     else "(" + ", ".join(f"{float(v):.6g}" for v in values) + ")")
            at = file_pixel_at(field, fx, fy)
            where = (f"col {int(np.floor(at[0] + 0.5))}, row {int(np.floor(at[1] + 0.5))} = "
                     if at is not None else "")
            picture = " (picture)" if display_stride(field) > 1 else ""
            readings.append(f"{name}: {where}{value}{picture}")
        return readings

    def _readout_at(self, x, y) -> str:
        """Map coordinates, then: while a sample's group is shown, each of its drawn datasets'
        own file column, row and native value under the point (:meth:`_placed_readings`);
        otherwise the selected row's PAINTED value there (a display value: the LUT input of a
        plain raster; the Raster tab reads exact native values)."""
        text = f"{x:.10g}, {y:.10g}"
        if self._group is not None:
            return "  ·  ".join([text, *self._placed_readings(x, y)])
        for rid in (self._selected_row, self._fallback_row):
            item = self._items.get(rid)
            if item is None or not item.isVisible() or item.image is None:
                continue
            p = item.mapFromView(QtCore.QPointF(x, y))
            i, j = int(np.floor(p.x())), int(np.floor(p.y()))
            img = item.image
            if img.ndim == 2 and 0 <= i < img.shape[0] and 0 <= j < img.shape[1]:
                text += f"  ·  {rid} = {img[i, j]:.6g}"
            break
        return text

    def _on_mouse_moved(self, pos) -> None:
        p = self.view.mapSceneToView(pos)
        self.readout.setText(self._readout_at(p.x(), p.y()))

    def _on_clicked(self, event) -> None:
        p = self.view.mapSceneToView(event.scenePos())
        rid = self._row_at(p.x(), p.y())
        if rid is not None:
            self.rowClicked.emit(rid)

    # -- overlays outside the stack -----------------------------------------------------------
    def set_overlays(self, rois=(), references=(), points=()) -> None:
        """ROI outlines (``(field, (row, col, h, w), label)`` in the field's pixels), reference
        layers (``VectorLayer`` already in the map CRS) and point sets (``(x, y)`` in the map
        CRS), drawn above every stack row."""
        from dynamix.geo.extrema_draw import to_axes

        for item in self._overlay_items:
            self.view.removeItem(item)
        self._overlay_items = []
        top = 1e6
        for field, (r, c, h, w), _label in rois:
            cols = np.array([c, c + w, c + w, c, c]) - 0.5
            rows = np.array([r, r, r + h, r + h, r]) - 0.5
            x, y = self._to_map(field, *to_axes(cols, rows, field.x_axis, field.y_axis))
            item = pg.PlotDataItem(x, y, pen=pg.mkPen(DERIVED_OUTLINE_COLOR, style=QtCore.Qt.DashLine))
            item.setZValue(top)
            self.view.addItem(item)
            self._overlay_items.append(item)
        for layer in references:
            xs, ys = [], []                   # one item per layer, its parts NaN-separated
            for feature in layer.features:
                for part in feature.parts:
                    part = np.asarray(part, dtype=np.float64)
                    xs.extend([*part[:, 0], np.nan])
                    ys.extend([*part[:, 1], np.nan])
            if not xs:
                continue
            item = pg.PlotDataItem(np.asarray(xs[:-1]), np.asarray(ys[:-1]), connect="finite",
                                   pen=pg.mkPen(REFERENCE_COLOR))
            item.setZValue(top)
            self.view.addItem(item)
            self._overlay_items.append(item)
        for x, y in points:
            item = pg.ScatterPlotItem(x=x, y=y, size=4)
            item.setZValue(top)
            self.view.addItem(item)
            self._overlay_items.append(item)
