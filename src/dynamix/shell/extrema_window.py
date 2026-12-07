# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Extrema window: one control for how the active layer's maxima are drawn on every view.

Each row proposes one of the layer's display tags through ``styleChanged(name, value)``, the
signal the Display section's controls use, so the main window files it on the layer and the
Raster tab, the Map and the Vector view repaint from the one record. Colour is a single colour
or a ramp over a number each maximum carries (:func:`dynamix.geo.extrema_draw.maxima_scalars`);
under a ramp the histogram shows those numbers at the scale on show and its two handles are the
ramp's limits. The window is non-modal and follows the active layer (:meth:`set_style`,
:meth:`set_scalars`); showing a style proposes nothing.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from dynamix.shell.levels_dialog import _HistogramDialog
from dynamix.shell.right_panel import _make_cmap_combo
from dynamix.shell.theme import contrast, current

__all__ = ["ExtremaWindow"]

#: What a ramp runs over: the record's value, the row's label and the histogram's axis.
_BY = (("modulus", "log₂ modulus", "log₂ M"), ("h", "Exponent h of the line", "h"), ("sign", "Sign", "sign"))
_ARROWS = (("off", "off"), ("wtmmm", "on WTMMM"), ("all", "on all maxima"))
#: The colour rows: the tag, the button's label, what it colours.
_SWATCHES = (
    ("color_extrema", "Maxima", "The maxima drawn as pixels, under a single colour and where a ramp has no number"),
    ("color_hchain_neg", "Negative", "The maxima the WTMM's Sign knob marked negative, under a single colour"),
    ("color_hchain", "Chains", "The chains where a view joins the maxima into lines"),
    ("color_arrows", "Arrows", "The gradient arrows"),
    ("color_vtrail", "Maxima lines", "The maxima lines across scales"),
)


class ExtremaWindow(_HistogramDialog):
    """See the module docstring."""

    #: A row moved: the display tag's name and its new value.
    styleChanged = QtCore.Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(np.zeros(1), "Extrema", parent)
        self._auto = True                       # the range follows the percentiles of what is shown
        self._colors: dict[str, str] = {}
        self.swatches: dict[str, QtWidgets.QPushButton] = {}
        outer = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        outer.addLayout(form)

        self.colour_combo = QtWidgets.QComboBox()
        for value, label in (("single", "Single colour"), ("ramp", "Ramp")):
            self.colour_combo.addItem(label, value)
        self.colour_combo.currentIndexChanged.connect(self._on_colour)
        colour_row = QtWidgets.QHBoxLayout()
        colour_row.addWidget(self.colour_combo, 1)
        for key in ("color_extrema", "color_hchain_neg", "color_hchain"):
            colour_row.addWidget(self._swatch(key))
        form.addRow("Colour", colour_row)

        # The ramp's rows: what it runs over, the ramp, the histogram with the two limits.
        self.ramp_rows = QtWidgets.QWidget()
        ramp_layout = QtWidgets.QVBoxLayout(self.ramp_rows)
        ramp_layout.setContentsMargins(0, 0, 0, 0)
        ramp_form = QtWidgets.QFormLayout()
        ramp_layout.addLayout(ramp_form)
        self.by_combo = QtWidgets.QComboBox()
        for value, label, _axis in _BY:
            self.by_combo.addItem(label, value)
        self.by_combo.setToolTip("The number the ramp runs over: the log₂ of each maximum's modulus, the "
                                 "least-squares exponent of the maxima line through its chain, or its sign")
        self.by_combo.currentIndexChanged.connect(
            lambda _i: self.styleChanged.emit("extrema_by", self.by_combo.currentData()))
        ramp_form.addRow("By", self.by_combo)
        self.ramp_combo = _make_cmap_combo()
        self.ramp_combo.currentTextChanged.connect(lambda name: self.styleChanged.emit("extrema_ramp", name))
        ramp_form.addRow("Ramp", self.ramp_combo)
        controls = QtWidgets.QHBoxLayout()
        ramp_layout.addLayout(controls)
        self._build_histogram_ui(ramp_layout, controls)
        self._plot.setMinimumHeight(140)
        self.auto_button = QtWidgets.QPushButton("Auto")
        self.auto_button.setToolTip("The ramp between the 2nd and 98th percentile of the scale on show")
        self.auto_button.clicked.connect(lambda: self.styleChanged.emit("extrema_range", ""))
        controls.addStretch(1)
        controls.addWidget(self.auto_button)
        self.range_region = pg.LinearRegionItem(values=(0.0, 1.0), brush=pg.mkBrush(None),
                                                pen=pg.mkPen(current().ink, width=1.5))
        self.range_region.sigRegionChangeFinished.connect(self._on_region)
        self._plot.addItem(self.range_region)
        self.empty_label = QtWidgets.QLabel("These maxima carry no number of this kind")
        self.empty_label.setProperty("muted", "true")
        ramp_layout.addWidget(self.empty_label)
        self.empty_label.hide()
        outer.addWidget(self.ramp_rows, 1)

        rest = QtWidgets.QFormLayout()
        outer.addLayout(rest)
        self.arrows_combo = QtWidgets.QComboBox()
        for value, label in _ARROWS:
            self.arrows_combo.addItem(label, value)
        self.arrows_combo.setToolTip("Arrows along the gradient's direction at the WTMMM of each chain, at every "
                                     "maximum, or none")
        self.arrows_combo.currentIndexChanged.connect(
            lambda _i: self.styleChanged.emit("arrows", self.arrows_combo.currentData()))
        arrows_row = QtWidgets.QHBoxLayout()
        arrows_row.addWidget(self.arrows_combo, 1)
        arrows_row.addWidget(self._swatch("color_arrows"))
        rest.addRow("Gradient arrows", arrows_row)
        self.isolated_check = QtWidgets.QCheckBox("Isolated maxima")
        self.isolated_check.setToolTip("The maxima that belong to no chain")
        self.isolated_check.toggled.connect(lambda on: self.styleChanged.emit("show_isolated", on))
        rest.addRow(self.isolated_check)
        self.lines_check = QtWidgets.QCheckBox("Maxima lines")
        self.lines_check.setToolTip("The maxima lines across scales, on the Raster tab and the Map")
        self.lines_check.toggled.connect(lambda on: self.styleChanged.emit("show_trails", on))
        lines_row = QtWidgets.QHBoxLayout()
        lines_row.addWidget(self.lines_check, 1)
        lines_row.addWidget(self._swatch("color_vtrail"))
        rest.addRow(lines_row)
        self.point_size_spin = self._size_spin("point_size", 0.1, 100.0)
        rest.addRow("Point size", self.point_size_spin)
        self.line_width_spin = self._size_spin("line_width", 0.05, 50.0)
        rest.addRow("Line width", self.line_width_spin)
        self._on_colour(emit=False)

    # -- rows ----------------------------------------------------------------------------------
    def _swatch(self, key: str) -> QtWidgets.QPushButton:
        label, tip = next((label, tip) for k, label, tip in _SWATCHES if k == key)
        button = QtWidgets.QPushButton(label)
        button.setToolTip(tip)
        button.clicked.connect(lambda _checked=False, k=key: self._on_swatch(k))
        self.swatches[key] = button
        return button

    def _size_spin(self, name: str, lo: float, hi: float) -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(2)
        spin.setSingleStep(0.5)
        spin.valueChanged.connect(lambda value, n=name: self.styleChanged.emit(n, float(value)))
        return spin

    def _pick_color(self, initial: str) -> "str | None":
        """The one seam to the platform's colour picker (tests replace it)."""
        color = QtWidgets.QColorDialog.getColor(QtGui.QColor(initial), self)
        return color.name() if color.isValid() else None

    def _on_swatch(self, key: str) -> None:
        chosen = self._pick_color(self._colors.get(key, current().ink))
        if chosen is not None:
            self._paint_swatch(key, chosen)
            self.styleChanged.emit(key, chosen)

    def _paint_swatch(self, key: str, colour: str) -> None:
        self._colors[key] = colour
        t = current()                           # the label in whichever of the theme's two tones reads on it
        ink = t.ink if contrast(colour, t.ink) >= contrast(colour, t.ground) else t.ground
        self.swatches[key].setStyleSheet(f"background-color: {colour}; color: {ink}")

    def _on_colour(self, _index: int = 0, emit: bool = True) -> None:
        ramp = self.colour_combo.currentData() == "ramp"
        self.ramp_rows.setVisible(ramp)
        if emit:
            self.styleChanged.emit("extrema_colour", self.colour_combo.currentData())

    def _on_region(self) -> None:
        lo, hi = self.range_region.getRegion()
        self._auto = False
        self.styleChanged.emit("extrema_range", f"{lo:.6g},{hi:.6g}")

    # -- sync ----------------------------------------------------------------------------------
    def set_style(self, style: dict) -> None:
        """Show ``style`` (the layer's display style) on every row; proposes nothing."""
        widgets = (self.colour_combo, self.by_combo, self.ramp_combo, self.arrows_combo, self.isolated_check,
                   self.lines_check, self.point_size_spin, self.line_width_spin, self.range_region)
        for w in widgets:
            w.blockSignals(True)
        try:
            for combo, key in ((self.colour_combo, "extrema_colour"), (self.by_combo, "extrema_by"),
                               (self.arrows_combo, "arrows")):
                at = combo.findData(style.get(key))
                if at >= 0:
                    combo.setCurrentIndex(at)
            self.ramp_combo.setCurrentText(str(style.get("extrema_ramp", "viridis")))
            self.isolated_check.setChecked(bool(style.get("show_isolated", False)))
            self.lines_check.setChecked(bool(style.get("show_trails", False)))
            self.point_size_spin.setValue(float(style.get("point_size", 3.0)))
            self.line_width_spin.setValue(float(style.get("line_width", 1.0)))
            for key, _label, _tip in _SWATCHES:
                if key in style:
                    self._paint_swatch(key, style[key])
            limits = style.get("extrema_range")
            self._auto = limits is None
            self.range_region.setRegion(limits if limits is not None else self._percentiles())
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._on_colour(emit=False)
        self._plot.setLabel("bottom", next(axis for value, _label, axis in _BY
                                           if value == self.by_combo.currentData()))

    def _percentiles(self) -> tuple:
        lo, hi = np.percentile(self._finite, [2.0, 98.0])
        return float(lo), float(hi)

    def set_scalars(self, values) -> None:
        """The numbers the ramp runs over at the scale on show, for the histogram; while no range
        is set its handles sit on their 2nd and 98th percentile."""
        v = np.asarray(values, dtype=np.float64).ravel()
        finite = v[np.isfinite(v)]
        self.empty_label.setVisible(finite.size == 0)
        self._finite = finite if finite.size else np.zeros(1)
        self._lo, self._hi = float(self._finite.min()), float(self._finite.max())
        if self._hi <= self._lo:
            self._hi = self._lo + 1.0
        width = (self._hi - self._lo) / 80.0
        self._bin_spin.blockSignals(True)
        self._bin_spin.setRange(width / 50.0, self._hi - self._lo)
        self._bin_spin.setSingleStep(width / 4.0)
        self._bin_spin.setValue(width)
        self._bin_spin.blockSignals(False)
        self._redraw_histogram()
        self._plot.setXRange(self._lo, self._hi, padding=0.02)
        if self._auto:
            self.range_region.blockSignals(True)
            self.range_region.setRegion(self._percentiles())
            self.range_region.blockSignals(False)
