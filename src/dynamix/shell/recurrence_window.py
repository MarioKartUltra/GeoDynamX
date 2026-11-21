# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The recurrence scope: a line's delay portrait and recurrence plot, its recurrence measures along
the line, and the curves that guide the embedding (the mutual information and the autocorrelation
against the delay, the false nearest neighbours and the correlation dimension against the embedding
dimension, with the correlation sums the dimension is fitted on). Reads the active result's
``recurrence`` entry; nothing recomputes here. The knobs are the tool's own: the marks on the
estimate curves (the delay, the embedding dimension, the radius range of the D₂ fit) are dragged to
set them through the owner. Lifecycle is main_window's: one window, fed at every landing.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from dynamix.shell.multifractal_window import Q_COLD, Q_WARM
from dynamix.shell.plot_zoom import WheelAxisViewBox
from dynamix.shell.theme import current
from dynamix.shell.window_fit import TOOL_WINDOW, fit_to_screen, remember_geometry, show_while_inactive

__all__ = ["RecurrenceWindow", "STRIPS"]

#: Measure key -> the name its strip is listed under.
STRIPS = {"DET": "determinism", "RR": "recurrence rate", "LAM": "laminarity", "L": "mean diagonal line",
          "TT": "trapping time", "ENTR": "diagonal-line entropy", "L_max": "longest diagonal line",
          "DIV": "divergence", "V_max": "longest vertical line", "V_ENTR": "vertical-line entropy", "TREND": "trend"}
_PORTRAIT_AXES = ((0, 1), (0, 2), (1, 2))
_PANELS = {"portrait": (0, 0, "delay portrait"), "matrix": (0, 1, "recurrence plot"),
           "delay": (0, 2, "mutual information and autocorrelation"), "neighbours": (0, 3, "false nearest neighbours"),
           "series": (1, 0, "the line"), "strip": (1, 1, ""), "sums": (1, 2, "correlation sums C(r)"),
           "dimension": (1, 3, "correlation dimension D₂")}
#: The recurrence plot's shades, ground to ink: a drawn pixel averages many cells of a long line's
#: matrix, and the power keeps a sparse block visible.
_SHADE_POWER = 0.4


class RecurrenceWindow(QtWidgets.QWidget):
    """Eight panels over one result; :meth:`set_result` redraws from a new one.

    ``physical(length_px) -> (value, unit)`` is the owner's conversion of a pixel length, for the
    distance and lag axes. ``set_params(values)`` is the owner's knob setter: with it the marks
    are movable and a finished drag sends the knobs it stands for; without it they only show."""

    exportRequested = QtCore.Signal()

    def __init__(self, result: dict, parent=None, physical=None, set_params=None):
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        self.setWindowTitle("Recurrence scope")
        theme = current()
        self._physical, self._set_params = physical, set_params
        self._per_px, self._unit = 1.0, "px"
        self._feeding = False
        self._result: dict = {}
        self._rec: dict = {}

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        bar = QtWidgets.QHBoxLayout()
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        bar.addWidget(self.note, 1)
        bar.addWidget(QtWidgets.QLabel("Strip"))
        self.strip_combo = QtWidgets.QComboBox()
        for key, name in STRIPS.items():
            self.strip_combo.addItem(name, key)
        self.strip_combo.setToolTip("The recurrence measure drawn along the line, one value per strip window")
        bar.addWidget(self.strip_combo)
        bar.addWidget(QtWidgets.QLabel("Portrait"))
        self.portrait_combo = QtWidgets.QComboBox()
        for a, b in _PORTRAIT_AXES:
            self.portrait_combo.addItem(f"coordinates {a + 1} and {b + 1}", (a, b))
        self.portrait_combo.setToolTip("Which two delay coordinates the portrait draws")
        bar.addWidget(self.portrait_combo)
        self.physical_check = QtWidgets.QCheckBox("Physical lengths")
        self.physical_check.setToolTip("Distances and lags in the field's unit; unchecked, in pixels")
        self.physical_check.setEnabled(physical is not None)
        self.physical_check.setChecked(physical is not None)
        bar.addWidget(self.physical_check)
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.clicked.connect(lambda _c=False: self.exportRequested.emit())
        bar.addWidget(self.export_button)
        outer.addLayout(bar)

        self._figure = pg.GraphicsLayoutWidget()
        self._figure.setBackground(theme.ground)
        outer.addWidget(self._figure, 1)
        self.plots = {name: self._figure.addPlot(row=row, col=col, title=title, viewBox=WheelAxisViewBox())
                      for name, (row, col, title) in _PANELS.items()}
        self.plots["matrix"].setAspectLocked(True)
        self.plots["matrix"].invertY(False)
        self.plots["strip"].setXLink(self.plots["matrix"])
        self.plots["series"].setXLink(self.plots["matrix"])
        self.plots["sums"].setLogMode(x=True, y=True)
        self.plots["delay"].addLegend(offset=(-5, 5))
        for col in range(4):
            self._figure.ci.layout.setColumnStretchFactor(col, 1)
        for plot in self.plots.values():
            for side in ("left", "bottom"):
                plot.getAxis(side).enableAutoSIPrefix(False)

        movable = set_params is not None
        amber = pg.mkPen(theme.amber, width=1.6)
        self.delay_line = pg.InfiniteLine(angle=90, movable=movable, pen=amber, label="Delay",
                                          labelOpts={"position": 0.92, "color": theme.amber})
        self.embedding_lines = [pg.InfiniteLine(angle=90, movable=movable, pen=amber, label="Embedding",
                                                labelOpts={"position": 0.92, "color": theme.amber}) for _ in range(2)]
        self.fit_region = pg.LinearRegionItem(movable=movable, pen=amber,
                                              brush=pg.mkBrush(pg.mkColor(theme.amber).red(),
                                                               pg.mkColor(theme.amber).green(),
                                                               pg.mkColor(theme.amber).blue(), 40))
        self.delay_line.sigPositionChangeFinished.connect(self._on_delay_dragged)
        for line in self.embedding_lines:
            line.sigPositionChangeFinished.connect(self._on_embedding_dragged)
        self.fit_region.sigRegionChangeFinished.connect(self._on_fit_dragged)
        if movable:
            self.delay_line.setToolTip("Drag to set Delay")
            self.fit_region.setToolTip("Drag the edges to set the radius range of the D₂ fit")

        redraw = lambda *_a: self.set_result(self._result)      # noqa: E731
        self.strip_combo.currentIndexChanged.connect(redraw)
        self.portrait_combo.currentIndexChanged.connect(redraw)
        self.physical_check.toggled.connect(redraw)
        self.set_result(result)
        fit_to_screen(self, 1500, 760)
        remember_geometry(self, "recurrence_window")

    @property
    def _glw(self) -> QtWidgets.QWidget:
        """The widget Export figure… renders."""
        return self._figure

    def figure_record(self) -> dict:
        """What an exported figure records: the embedding, the threshold and the Theiler window as
        used, the measures, the strip drawn and the length unit of the axes."""
        rec, record = self._rec, self._result.get("record") or {}
        return {"window": "recurrence_scope", "panels": list(self.plots),
                "embedding": rec.get("m"), "delay": rec.get("delay"), "norm": rec.get("norm"),
                "theiler": rec.get("theiler"), "radius": rec.get("radius"), "line": record.get("line"),
                "measures": dict(rec.get("measures") or {}), "strip": self.strip_combo.currentData(),
                "strip_window": rec.get("window"), "fit": list((rec.get("correlation") or {}).get("fit", ())),
                "length_unit": self._unit, "unit_per_px": self._per_px}

    def set_result(self, result: dict) -> None:
        self._result = result or {}
        self._rec = self._result.get("recurrence") or {}
        self._feeding = True                    # the marks move to the result's values: no knob is sent
        try:
            for plot in self.plots.values():
                plot.clear()
            self.plots["delay"].legend.clear()
            if not self._rec:
                self.note.setText("no recurrence result on the active layer")
                return
            self._draw(self._rec)
        finally:
            self._feeding = False

    # -- drawing -------------------------------------------------------------------------------

    def _length_scale(self, length_px: float) -> tuple[float, str]:
        """``(unit per pixel, unit)`` for the distance and lag axes, read once at the line's
        length; pixels without a conversion or with the switch off."""
        if self._physical is None or not self.physical_check.isChecked() or not length_px > 0:
            return 1.0, "px"
        got = self._physical(float(length_px))
        if got is None or got[1] == "px":
            return 1.0, "px"
        return float(got[0]) / float(length_px), str(got[1])

    def _draw(self, rec: dict) -> None:
        theme = current()
        ink, muted = pg.mkColor(theme.ink), pg.mkColor(theme.ink_muted)
        cold, warm = pg.mkColor(*Q_COLD), pg.mkColor(*Q_WARM)
        dotted = QtCore.Qt.PenStyle.DotLine
        s, x = np.asarray(rec["s"], float), np.asarray(rec["x"], float)
        m, delay = int(rec["m"]), int(rec["delay"])
        k, unit = self._per_px, self._unit = self._length_scale(float(s[-1] - s[0]) if s.size > 1 else 0.0)

        series = self.plots["series"]
        series.plot(k * s, x, pen=pg.mkPen(ink, width=1.0), connect="finite")
        series.setLabel("bottom", f"distance ({unit})")
        series.setLabel("left", "value")

        matrix = np.asarray(rec["matrix"])
        n = matrix.shape[0]
        step = float(s[1] - s[0]) if s.size > 1 else 1.0
        image = pg.ImageItem(matrix * np.uint8(255), levels=(0, 255), autoDownsample=True)
        ground = np.array(pg.mkColor(theme.ground).getRgb()[:3], dtype=float)
        shade = (np.arange(256) / 255.0) ** _SHADE_POWER
        image.setLookupTable((ground + shade[:, None] * (np.array(ink.getRgb()[:3], dtype=float) - ground)).astype(np.ubyte))
        origin = k * (float(s[0]) - 0.5 * step)
        image.setRect(QtCore.QRectF(origin, origin, k * n * step, k * n * step))
        plot = self.plots["matrix"]
        plot.addItem(image)
        plot.setLabel("bottom", f"distance ({unit})")
        plot.setLabel("left", f"distance ({unit})")

        portrait = np.asarray(rec["portrait"], float)
        a, b = self.portrait_combo.currentData()
        plot = self.plots["portrait"]
        if portrait.shape[1] < 2:
            plot.setTitle("delay portrait: needs Embedding 2 or more")
        else:
            if b >= portrait.shape[1]:
                a, b = 0, 1
            plot.plot(portrait[:, a], portrait[:, b], pen=pg.mkPen(cold, width=0.8), connect="finite")
            plot.setTitle("delay portrait")
            lag = lambda c: "x(s)" if c == 0 else f"x(s + {c * delay} px)"      # noqa: E731
            plot.setLabel("bottom", lag(a))
            plot.setLabel("left", lag(b))

        key = self.strip_combo.currentData()
        strips = rec["strips"]
        plot = self.plots["strip"]
        plot.plot(k * np.asarray(strips["s"], float), np.asarray(strips[key], float), pen=pg.mkPen(warm, width=1.4),
                  symbol="o", symbolSize=4, symbolBrush=warm, symbolPen=None)
        plot.setTitle(f"{STRIPS[key]} along the line")
        plot.addLine(y=float(rec["measures"][key]), pen=pg.mkPen(muted, style=dotted))     # the whole line's value
        plot.setLabel("bottom", f"distance ({unit})")
        plot.setLabel("left", key)

        mi, ac = rec["mutual_information"], rec["autocorrelation"]
        plot = self.plots["delay"]
        lags = k * np.asarray(mi["lag"], float)
        plot.plot(lags[1:], np.asarray(mi["value"], float)[1:], pen=pg.mkPen(cold, width=1.4), connect="finite",
                  name="mutual information (nats)")
        plot.plot(lags, np.asarray(ac["value"], float), pen=pg.mkPen(warm, width=1.2), connect="finite",
                  name="autocorrelation")
        plot.addLine(y=0.0, pen=pg.mkPen(muted, style=dotted))
        if mi["first_minimum"] is not None:
            plot.addLine(x=k * mi["first_minimum"], pen=pg.mkPen(cold, style=dotted), label="first minimum",
                         labelOpts={"position": 0.78, "color": cold})
        if ac["first_zero"] is not None:
            plot.addLine(x=k * ac["first_zero"], pen=pg.mkPen(warm, style=dotted), label="first zero",
                         labelOpts={"position": 0.64, "color": warm})
        self.delay_line.setValue(k * delay)
        plot.addItem(self.delay_line)
        plot.setLabel("bottom", f"delay ({unit})")

        fnn = rec["false_neighbours"]
        plot = self.plots["neighbours"]
        plot.plot(np.asarray(fnn["m"], float), np.asarray(fnn["fraction"], float), pen=pg.mkPen(ink, width=1.4),
                  symbol="o", symbolSize=6, symbolBrush=ink, symbolPen=None, connect="finite")
        plot.setLabel("bottom", "embedding dimension m")
        plot.setLabel("left", "fraction of false neighbours")

        corr = rec["correlation"]
        radii, sums = np.asarray(corr["radius"], float), np.asarray(corr["sums"], float)
        plot = self.plots["sums"]
        for row in range(sums.shape[0]):
            ok = np.isfinite(sums[row]) & (sums[row] > 0)
            if ok.sum() < 2:
                continue
            t = row / max(sums.shape[0] - 1, 1)
            colour = pg.mkColor(*(int(round(c + t * (w - c))) for c, w in zip(Q_COLD, Q_WARM)))
            plot.plot(radii[ok], sums[row][ok], pen=pg.mkPen(colour, width=2.2 if row == m - 1 else 1.0))
        plot.setLabel("bottom", f"radius r (m = 1 blue to {sums.shape[0]} red, m = {m} heavy)")
        lo, hi = corr["fit"]
        if lo > 0 and hi > 0:
            self.fit_region.setRegion((np.log10(lo), np.log10(hi)))
            plot.addItem(self.fit_region)

        dims, d2, error = (np.asarray(corr[name], float) for name in ("m", "dimension", "error"))
        ok = np.isfinite(d2)
        plot = self.plots["dimension"]
        plot.plot(dims[ok], d2[ok], pen=pg.mkPen(ink, width=1.4), symbol="o", symbolSize=6, symbolBrush=ink, symbolPen=None)
        if ok.any():
            plot.addItem(pg.ErrorBarItem(x=dims[ok], y=d2[ok], height=2.0 * np.nan_to_num(error[ok]), beam=0.2,
                                         pen=pg.mkPen(muted)))
        plot.setLabel("bottom", "embedding dimension m")
        plot.setLabel("left", "D₂")
        for line, name in zip(self.embedding_lines, ("neighbours", "dimension")):
            line.setValue(m)
            self.plots[name].addItem(line)

        q = rec["measures"]
        text = [f"Embedding {m}", f"Delay {delay} px", f"{n} vectors", f"radius {rec['radius']:.4g}",
                f"RR {q['RR']:.3f}", f"DET {q['DET']:.3f}", f"LAM {q['LAM']:.3f}", f"L {q['L']:.2f}",
                f"L max {q['L_max']:.0f}", f"ENTR {q['ENTR']:.2f}", f"TT {q['TT']:.2f}",
                f"strip window {rec['window']} px", f"Theiler {rec['theiler']} px", f"{rec['norm']} norm"]
        if np.isfinite(d2[m - 1]):
            text.append(f"D₂ {d2[m - 1]:.2f} ± {error[m - 1]:.2f} at m {m}")
        text += [str(w) for w in self._result.get("warnings") or []]
        self.note.setText(" · ".join(text))

    # -- the marks set the tool's knobs --------------------------------------------------------

    def _send(self, values: dict) -> None:
        if self._set_params is not None and not self._feeding:
            self._set_params(values)

    def _on_delay_dragged(self, line) -> None:
        if self._feeding or not self._rec:
            return
        delay = max(int(round(line.value() / self._per_px)), 1)
        if delay == int(self._rec["delay"]):
            line.setValue(self._per_px * delay)             # back onto the whole pixel it stands for
        else:
            self._send({"delay": delay})

    def _on_embedding_dragged(self, line) -> None:
        if self._feeding or not self._rec:
            return
        top = int(np.asarray(self._rec["correlation"]["m"]).max())
        m = min(max(int(round(line.value())), 1), top)
        if m == int(self._rec["m"]):
            line.setValue(m)
        else:
            self._send({"embedding": m})

    def _on_fit_dragged(self, region) -> None:
        if self._feeding or not self._rec:
            return
        sigma = float(self._rec["correlation"].get("sigma") or 0.0)
        if not sigma > 0:
            return
        lo, hi = (float(10.0 ** v) / sigma for v in region.getRegion())
        self._send({"fit_lo": float(f"{lo:.3g}"), "fit_hi": float(f"{hi:.3g}")})
