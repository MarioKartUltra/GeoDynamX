# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Scaling checks window: a leaders result's sample sets fitted over a draggable range, with
the checks theory supplies drawn beside the fit.

Four panels over one fit range, which either upper panel moves:

- log₂ S(q, a) against log₂ a at q = 1, 2 and 3, with the lines fitted inside the range;
- ζ(q)/q between neighbouring scales (:func:`dynamix.core.consistency.local_zeta`), flat where
  the set scales and drifting where the fitted exponent blends several;
- ζ(q) of the set, of a second set of the same result and of the fits held from other results,
  with the level the coefficients as computed must pass (d, or d − η q once the lift is taken
  out) and the order at which the second set passes it
  (:func:`~dynamix.core.consistency.critical_order`), above which leaders and coefficients share
  their exponents;
- ζ(q) − q ζ(1) of the same curves, the part no lift, integration or normalization moves.

The fit is the core's :func:`dynamix.core.leaders.structure_fit` on positive orders. "Hold" keeps
the current ζ(q) for the session, in every Scaling checks window, so a layer analysed with another
wavelet, lift, disc radius or transform is read against it. Every change publishes the fit
(``fitChanged``).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from dynamix.core import consistency, leaders
from dynamix.model.samples import LABELS
from dynamix.shell.multifractal_window import PhysicalAxis, WheelAxisViewBox, _q_color, tip_sample_sets
from dynamix.shell.shared_range import SharedRangeFollower
from dynamix.shell.theme import current
from dynamix.shell.window_fit import TOOL_WINDOW, show_while_inactive

__all__ = ["ConsistencyWindow"]

#: The orders drawn in the two upper panels.
ORDERS = (1.0, 2.0, 3.0)
#: How many held fits a session keeps; the oldest goes first.
HELD_MAX = 6


class ConsistencyWindow(SharedRangeFollower, QtWidgets.QDialog):
    """ζ(q) of one sample set over a chosen range, against the checks on a scaling fit."""

    #: The current fit, published on every change: ``name``, ``kind``, ``set``, ``q``, ``zeta``,
    #: ``zeta_err``, ``frame``, ``gamma``, ``range`` (log₂ a), ``drift`` (the least and the
    #: greatest ζ(2)/2 between neighbouring scales inside the range), ``sobolev`` and, with a
    #: second set, ``agreement`` (:func:`dynamix.core.consistency.agreement`).
    fitChanged = QtCore.Signal(object)

    #: The fits held for the session, shared by every instance: ``name``, ``q``, ``zeta`` in the
    #: original frame and the fit's own lift ``gamma``, so each window draws them in its frame.
    held: list = []

    def __init__(self, samples: dict, *, gamma: float = 0.0, levels=None, source: str = "",
                 parent=None, physical_of_log2a=None):
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        self.setModal(False)
        self._samples = samples
        self._gamma = float(gamma)
        self._d = float(samples.get("d", 2))
        self._source = source
        self._physical = physical_of_log2a
        self._tables: dict = {}
        self._fit: dict | None = None
        self._syncing = False
        self._held_items: list = []
        self.setWindowTitle(f"Scaling checks — {source}" if source else "Scaling checks")
        log2_scales = np.log2(np.asarray(samples["scales"], dtype=np.float64))
        self._span = (float(log2_scales[0]), float(log2_scales[-1]))
        lo, hi = levels if levels is not None and None not in levels else self._span
        self._build_ui(float(lo), float(hi))
        self._refit()

    # -- public -----------------------------------------------------------------------------
    def current_fit(self) -> dict | None:
        return self._fit

    def set_scale_window(self, log2_a_min: float, log2_a_max: float) -> None:
        """The user's path: the regions move, the fit follows and the range is published."""
        self._regions[0].setRegion((float(log2_a_min), float(log2_a_max)))

    _apply_scale_window = set_scale_window

    def hold(self) -> None:
        """Keep the current ζ(q) for the session, the oldest held fit making room."""
        if self._fit is None:
            return
        held = type(self).held
        q, lifted = self._fit["q"], self._fit["gamma"] if self._fit["frame"] == "integrated" else 0.0
        held.append({"name": self._fit["name"], "q": q.copy(), "zeta": self._fit["zeta"] - lifted * q,
                     "gamma": self._fit["gamma"]})
        del held[:-HELD_MAX]
        self._draw_held()

    def clear_held(self) -> None:
        type(self).held.clear()
        self._draw_held()

    # -- the exported figure ------------------------------------------------------------------
    def _export_figure(self) -> None:
        from dynamix.shell.spectra_board import ancestor_with

        main = ancestor_with(self.parentWidget(), "_export_comparison_figure")
        if main is not None:
            main._export_comparison_figure(self, "scaling_checks")

    def figure_record(self) -> dict:
        """What an exported figure records: the panels' axes, the set and the set it is held
        against, the orders drawn, q max, the frame with the lift η and d, the fit range in log₂ a
        with the levels inside it, ζ(q) with its errors, the drift of ζ(2)/2 inside the range, the
        order at which the exponents as computed reach d, the two sets' agreement, the Sobolev
        check and the names of the held fits drawn beside them."""
        from dynamix.model.spectra_board import plain

        fit = self._fit or {}
        return plain({"window": "scaling_checks", "source": self._source,
                      "panels": [{"x": p.getAxis("bottom").labelText, "y": p.getAxis("left").labelText}
                                 for p in (self.sf_plot, self.local_plot, self.zeta_plot, self.part_plot)],
                      "set": self.set_combo.currentData(), "against": self.against_combo.currentData(),
                      "orders": ORDERS, "q_max": self.q_spin.value(), "frame": self.frame_combo.currentText(),
                      "eta": self._gamma, "d": self._d, "scale_window": fit.get("range"),
                      "levels": fit.get("levels"), "q": fit.get("q"), "zeta": fit.get("zeta"),
                      "zeta_err": fit.get("zeta_err"), "drift": fit.get("drift"),
                      "critical_order": fit.get("critical_order"), "agreement": fit.get("agreement"),
                      "sobolev": fit.get("sobolev"), "held": [entry["name"] for entry in type(self).held]})

    # -- ui ---------------------------------------------------------------------------------
    def _build_ui(self, lo: float, hi: float) -> None:
        from dynamix.shell.window_fit import fit_to_screen, remember_geometry

        layout = QtWidgets.QVBoxLayout(self)
        controls = QtWidgets.QHBoxLayout()
        names = list(self._samples["sets"])
        controls.addWidget(QtWidgets.QLabel("Set"))
        self.set_combo = QtWidgets.QComboBox()
        for name in names:
            self.set_combo.addItem(LABELS.get(name, name), name)
        tip_sample_sets(self.set_combo)
        controls.addWidget(self.set_combo)
        controls.addWidget(QtWidgets.QLabel("Against"))
        self.against_combo = QtWidgets.QComboBox()
        self.against_combo.addItem("none", None)
        for name in names:
            self.against_combo.addItem(LABELS.get(name, name), name)
        self.against_combo.setToolTip("A second set of the same result, fitted over the same range; with the "
                                      "coefficients, the order at which they reach d is marked")
        if "coefficients" in names and names[0] != "coefficients":
            self.against_combo.setCurrentIndex(1 + names.index("coefficients"))
        controls.addWidget(self.against_combo)
        controls.addWidget(QtWidgets.QLabel("q max"))
        self.q_spin = QtWidgets.QDoubleSpinBox()
        self.q_spin.setRange(max(ORDERS), 10.0)         # the panels draw every order in ORDERS
        self.q_spin.setSingleStep(0.5)
        self.q_spin.setDecimals(1)
        self.q_spin.setValue(5.0)
        self.q_spin.setToolTip("Positive orders 0.5, 1, … up to this one; negative orders depend on the wavelet")
        controls.addWidget(self.q_spin)
        controls.addWidget(QtWidgets.QLabel("Frame"))
        self.frame_combo = QtWidgets.QComboBox()
        self.frame_combo.addItems(["original", "integrated"])
        self.frame_combo.setEnabled(bool(self._gamma))
        self.frame_combo.setToolTip(f"lift η = {self._gamma:g}: the original frame takes η q out of ζ(q)"
                                    if self._gamma else "lift η = 0: both frames coincide")
        controls.addWidget(self.frame_combo)
        controls.addWidget(self._make_follow_check())
        controls.addStretch(1)
        self.hold_button = QtWidgets.QPushButton("Hold")
        self.hold_button.setToolTip("Keep this ζ(q) for the session: it is drawn in every Scaling checks window, "
                                    "so another layer is read against it")
        self.hold_button.clicked.connect(lambda _c=False: self.hold())
        self.clear_button = QtWidgets.QPushButton("Clear held")
        self.clear_button.clicked.connect(lambda _c=False: self.clear_held())
        controls.addWidget(self.hold_button)
        controls.addWidget(self.clear_button)
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.setToolTip("These plots as a PNG, with a record naming the fit and the checks")
        self.export_button.clicked.connect(lambda _c=False: self._export_figure())
        controls.addWidget(self.export_button)
        layout.addLayout(controls)
        for widget in (self.set_combo, self.against_combo, self.frame_combo):
            widget.currentIndexChanged.connect(lambda _i: self._refit())
        self.q_spin.valueChanged.connect(lambda _v: self._refit())

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground(current().ground)
        layout.addWidget(self._glw, 1)
        ink, muted, amber = current().ink, current().ink_muted, current().amber
        band = pg.mkColor(amber)
        band.setAlpha(28)
        self._regions = []
        self.sf_plot = self._glw.addPlot(row=0, col=0, viewBox=WheelAxisViewBox())
        self.local_plot = self._glw.addPlot(row=0, col=1, viewBox=WheelAxisViewBox())
        self.zeta_plot = self._glw.addPlot(row=1, col=0, viewBox=WheelAxisViewBox())
        self.part_plot = self._glw.addPlot(row=1, col=1, viewBox=WheelAxisViewBox())
        for plot, left in ((self.sf_plot, "log₂ S(q, a)"), (self.local_plot, "ζ(q)/q between neighbouring scales")):
            plot.setLabel("bottom", "log₂ a")
            plot.setLabel("left", left)
            plot.getAxis("left").enableAutoSIPrefix(False)
            if self._physical is not None:
                plot.setAxisItems({"top": PhysicalAxis(self._physical)})
                plot.showAxis("top")
            region = pg.LinearRegionItem(values=(lo, hi), orientation="vertical", brush=pg.mkBrush(band),
                                         pen=pg.mkPen(amber))
            region.setBounds(self._span)
            region.sigRegionChanged.connect(lambda r: self._on_region(r))
            plot.addItem(region)
            self._regions.append(region)
        for plot, left in ((self.zeta_plot, "ζ(q)"), (self.part_plot, "ζ(q) − q ζ(1)")):
            plot.setLabel("bottom", "q")
            plot.setLabel("left", left)
            plot.getAxis("left").enableAutoSIPrefix(False)
        self.zeta_plot.addLegend(offset=(8, 8))
        self.part_plot.addLegend(offset=(8, -8))
        self._sf_points, self._sf_lines, self._local_curves = [], [], []
        for i, q in enumerate(ORDERS):
            colour = _q_color(i, len(ORDERS))
            self._sf_points.append(pg.PlotDataItem(pen=None, symbol="o", symbolSize=6, symbolPen=None,
                                                   symbolBrush=colour))
            self._sf_lines.append(pg.PlotDataItem(pen=pg.mkPen(colour, style=QtCore.Qt.DashLine, width=1.6)))
            self._local_curves.append(pg.PlotDataItem(pen=pg.mkPen(colour, width=1.4), symbol="o", symbolSize=5,
                                                      symbolPen=None, symbolBrush=colour, name=f"q = {q:g}"))
            self.sf_plot.addItem(self._sf_points[-1])
            self.sf_plot.addItem(self._sf_lines[-1])
            self.local_plot.addItem(self._local_curves[-1])
        self.local_plot.addLegend(offset=(-8, 8))
        for curve in self._local_curves:
            self.local_plot.legend.addItem(curve, curve.name())
        self._d_line = pg.PlotDataItem(pen=pg.mkPen(muted, style=QtCore.Qt.DotLine))
        self._pc_line = pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen(muted, style=QtCore.Qt.DotLine))
        self.zeta_plot.addItem(self._d_line)
        self.zeta_plot.addItem(self._pc_line)
        self._curves = {}
        for plot, key in ((self.zeta_plot, "zeta"), (self.part_plot, "part")):
            main = pg.PlotDataItem(pen=pg.mkPen(ink, width=1.6), symbol="o", symbolSize=6, symbolPen=None,
                                   symbolBrush=ink, name="set")
            other = pg.PlotDataItem(pen=pg.mkPen(muted, style=QtCore.Qt.DashLine, width=1.4), symbol="s",
                                    symbolSize=5, symbolPen=None, symbolBrush=muted, name="against")
            plot.addItem(main)
            plot.addItem(other)
            self._curves[key] = (main, other)
        self.readout = QtWidgets.QLabel("")
        self.readout.setProperty("reading", "true")
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        fit_to_screen(self, 1040, 800)
        remember_geometry(self, "scaling_checks")

    # -- the fit ----------------------------------------------------------------------------
    def _q(self) -> np.ndarray:
        return np.round(np.arange(0.5, float(self.q_spin.value()) + 1e-9, 0.5), 6)

    def _table(self, name: str, q: np.ndarray) -> dict:
        key = (name, float(q[-1]))
        if key not in self._tables:
            one = {**self._samples, "sets": {name: self._samples["sets"][name]}}
            self._tables[key] = leaders.tables(one, q)[name]
        return self._tables[key]

    def _on_region(self, moved) -> None:
        if self._syncing:
            return
        self._syncing = True
        lo, hi = moved.getRegion()
        for region in self._regions:
            if region is not moved:
                region.setRegion((lo, hi))
        self._syncing = False
        self._refit()
        self._publish_range(float(lo), float(hi))

    def _refit(self) -> None:
        name, other = self.set_combo.currentData(), self.against_combo.currentData()
        frame = self.frame_combo.currentText()
        lo, hi = sorted(float(v) for v in self._regions[0].getRegion())
        q, d = self._q(), self._d
        table = self._table(name, q)
        fit = leaders.structure_fit(table, lo, hi, gamma=self._gamma, frame=frame, d=int(d))
        lift = self._gamma if frame == "original" else 0.0
        x = np.asarray(table["log2_scales"], dtype=np.float64)
        local = consistency.local_zeta(table, gamma=self._gamma, frame=frame, d=int(d))
        inside = (x >= lo - 1e-9) & (x <= hi + 1e-9)
        for i, order in enumerate(ORDERS):
            row = int(np.flatnonzero(np.isclose(q, order))[0])
            y = np.asarray(table["tau_qa"], dtype=np.float64)[row] + (d - lift * order) * x
            ok = np.isfinite(y)
            self._sf_points[i].setData(x[ok], y[ok] - (y[ok][0] if ok.any() else 0.0))
            use = ok & inside
            if use.sum() >= 2:
                slope, at_zero = np.polyfit(x[use], y[use] - y[ok][0], 1)
                ends = np.array([lo, hi])
                self._sf_lines[i].setData(ends, at_zero + slope * ends)
            else:
                self._sf_lines[i].setData([], [])
            z = local["zeta"][row] / order
            keep = np.isfinite(z)
            self._local_curves[i].setData(local["log2_a"][keep], z[keep])
        zeta = np.asarray(fit["zeta"], dtype=np.float64)
        label = LABELS.get(name, name)
        self._set_curve("zeta", 0, q, zeta, label)
        self._set_curve("part", 0, q, consistency.nonlinear_part(q, zeta), label)
        agreement = None
        self._d_line.setData([0.0, float(q[-1])], [d, d - lift * float(q[-1])])
        p_c = consistency.critical_order(q, zeta + lift * q, d)
        if other is not None and other != name:
            second = leaders.structure_fit(self._table(other, q), lo, hi, gamma=self._gamma, frame=frame, d=int(d))
            agreement = consistency.agreement(fit, second, d, lift=lift)
            p_c = agreement["critical_order"]
            other_label = LABELS.get(other, other)
            self._set_curve("zeta", 1, q, second["zeta"], other_label)
            self._set_curve("part", 1, q, consistency.nonlinear_part(q, second["zeta"]), other_label)
        else:
            for key in ("zeta", "part"):
                self._curves[key][1].setData([], [])
        self._pc_line.setVisible(bool(np.isfinite(p_c)))
        if np.isfinite(p_c):
            self._pc_line.setPos(p_c)
        two = int(np.flatnonzero(np.isclose(q, 2.0))[0])
        pairs = (local["log2_a"] >= lo) & (local["log2_a"] <= hi) & np.isfinite(local["zeta"][two])
        drift = ((float(local["zeta"][two][pairs].min()) / 2.0, float(local["zeta"][two][pairs].max()) / 2.0)
                 if pairs.any() else (float("nan"), float("nan")))
        a_lo, a_hi = 2.0 ** lo, 2.0 ** hi
        named = f"{label} · {a_lo:.3g}–{a_hi:.3g} px"
        self._fit = {"name": f"{self._source} · {named}" if self._source else named, "kind": "scaling checks",
                     "set": name, "q": q, "zeta": zeta, "zeta_err": np.asarray(fit["zeta_err"], dtype=np.float64),
                     "tau": np.asarray(fit["tau"], dtype=np.float64), "frame": frame, "gamma": self._gamma,
                     "range": (lo, hi), "levels": int(np.asarray(fit["levels"]).size), "drift": drift,
                     "critical_order": p_c, "sobolev": fit["sobolev"], "agreement": agreement}
        self.readout.setText(self._reading(label, other))
        self._draw_held()
        self.fitChanged.emit(self._fit)

    def _set_curve(self, key: str, which: int, q, values, label: str) -> None:
        curve = self._curves[key][which]
        values = np.asarray(values, dtype=np.float64)
        ok = np.isfinite(values)
        curve.setData(np.asarray(q)[ok], values[ok])
        plot = self.zeta_plot if key == "zeta" else self.part_plot
        plot.legend.removeItem(curve)
        plot.legend.addItem(curve, label)

    def _draw_held(self) -> None:
        for plot, item in self._held_items:
            plot.legend.removeItem(item)
            plot.removeItem(item)
        self._held_items = []
        held = type(self).held
        integrated = self.frame_combo.currentText() == "integrated"
        for i, entry in enumerate(held):
            pen = pg.mkPen(_q_color(i, max(len(held), 2)), width=1.2)
            shown = entry["zeta"] + (entry["gamma"] if integrated else 0.0) * entry["q"]
            for plot, values in ((self.zeta_plot, shown),
                                 (self.part_plot, consistency.nonlinear_part(entry["q"], entry["zeta"]))):
                ok = np.isfinite(values)
                item = pg.PlotDataItem(np.asarray(entry["q"])[ok], np.asarray(values)[ok], pen=pen)
                plot.addItem(item)
                plot.legend.addItem(item, entry["name"])
                self._held_items.append((plot, item))

    def _reading(self, label: str, other) -> str:
        fit = self._fit
        q, zeta = fit["q"], fit["zeta"]
        at = lambda order: float(zeta[np.flatnonzero(np.isclose(q, order))[0]])
        lo, hi = fit["range"]
        parts = [f"{label} · ζ(1) = {at(1.0):.3f} · ζ(2) = {at(2.0):.3f} · {2.0 ** lo:.3g}–{2.0 ** hi:.3g} px, "
                 f"{fit['levels']} levels" + (f" · lift η = {fit['gamma']:g}, {fit['frame']} frame" if fit["gamma"] else "")]
        low, high = fit["drift"]
        if np.isfinite(low):
            parts.append(f"ζ(2)/2 between neighbouring scales inside the range: {low:.2f} to {high:.2f} "
                         f"(a scaling range keeps it flat)")
        agreement = fit["agreement"]
        if agreement is not None:
            text = f"against {LABELS.get(other, other)}: largest |difference| in ζ {agreement['largest']:.3f}"
            sig = agreement["in_sigma"][np.isfinite(agreement["in_sigma"])]
            if sig.size:
                text += f" ({sig.max():.1f} σ)"
            if np.isfinite(agreement["critical_order"]):
                text += f"; as computed it reaches d at p = {agreement['critical_order']:.2f}"
                if np.isfinite(agreement["largest_above"]):
                    text += f", above which the largest is {agreement['largest_above']:.3f}"
                    if other == "coefficients" or fit["set"] == "coefficients":
                        text += " (leaders and coefficients share their exponents there)"
            parts.append(text)
        sobolev = fit["sobolev"]
        if np.isfinite(sobolev["margin"]):
            parts.append("Sobolev embeddings " + ("hold" if sobolev["holds"] else
                                                  f"fail at q = {sobolev['at_q']:g}")
                         + f" (margin {sobolev['margin']:+.3f})")
        return "\n".join(parts)
