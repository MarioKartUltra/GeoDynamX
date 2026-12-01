# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The Log-cumulants window: the cumulants of ln ℓ against log₂ a, one regression each.

One per-level sample set at a time (:mod:`dynamix.model.samples`: the wavelet leaders' sets, the
WTMM's WTMMM sets and its complete chains). Four panels, C₁(a) to C₄(a) (the mean, variance,
third and fourth cumulant of ln ℓ per level), each with its own draggable fit range and its own
regression against ln a: c_m is that slope, in the leaders literature's sign (c₂ < 0 for a
multifractal, the variance of ln ℓ growing towards fine scales), shown with its standard error, R²
and the number of levels fitted (Wendt, Abry and Jaffard 2007, eq. 8; Castaing, Gagne and
Hopfinger 1990). The readout states that convention and prints Arneodo's c₂ = −c₂ beside it. The
ranges move together while "sync ranges" is on. In the original frame c₁ loses the
coefficient lift η. Every change publishes the cumulant expansion (``fitChanged``)
for the construction window: τ(q) = −d + c₁ q + c₂ q²/2 + c₃ q³/6 + c₄ q⁴/24 and its h(q),
D(h) and c(q).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from dynamix.core import spectra
from dynamix.shell.multifractal_window import PhysicalAxis, WheelAxisViewBox, tip_sample_sets
from dynamix.shell.theme import current
from dynamix.shell.shared_range import SharedRangeFollower
from dynamix.shell.window_fit import TOOL_WINDOW, show_while_inactive

__all__ = ["LogCumulantsWindow"]

ORDERS = (1, 2, 3, 4)
_NAMES = {1: "C₁(a): mean of ln ℓ", 2: "C₂(a): variance of ln ℓ", 3: "C₃(a): third cumulant",
          4: "C₄(a): fourth cumulant"}
_SUB = {1: "₁", 2: "₂", 3: "₃", 4: "₄"}
#: The q grid the published expansion is evaluated on.
Q_GRID = np.round(np.arange(-3.0, 6.001, 0.25), 6)


class LogCumulantsWindow(SharedRangeFollower, QtWidgets.QDialog):
    """c₁..c₄ off one sample set, each over its own fit range."""

    #: The current expansion, published on every change: ``name``, ``kind``, ``cumulants``
    #: (``c1``..``c4`` and per order ``sigma``, ``r2``, ``n``), ``q``, ``tau``, ``h``, ``D``, ``cq``.
    fitChanged = QtCore.Signal(object)

    def __init__(self, sets: dict, *, gamma: float = 0.0, levels=None, source: str = "", d: float = 2.0,
                 parent=None, physical_of_log2a=None):
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        self.setModal(False)
        self._sets = {k: v for k, v in sets.items() if v.get("mods") and v.get("scales") is not None}
        if not self._sets:
            raise ValueError("LogCumulantsWindow needs at least one per-level sample set")
        self._d = float(d)
        self._gamma = float(gamma)
        self._source = source
        self._physical = physical_of_log2a
        self._moments: dict = {}
        self._fit: dict | None = None
        self._syncing = False
        self.setWindowTitle(f"Log-cumulants — {source}" if source else "Log-cumulants")
        log2_s = np.log2(np.asarray(next(iter(self._sets.values()))["scales"], dtype=np.float64))
        self._span = (float(log2_s.min()), float(log2_s.max()))
        lo, hi = levels if levels is not None and None not in levels else self._span
        self._build_ui(float(lo), float(hi))
        self._refit()

    # -- public -----------------------------------------------------------------------------
    def current_fit(self) -> dict | None:
        return self._fit

    def ranges(self) -> list:
        """``[(log2_a_min, log2_a_max)]`` per order."""
        return [tuple(float(v) for v in r.getRegion()) for r in self.regions]

    def _set_regions(self, log2_a_min: float, log2_a_max: float) -> None:
        """Every order's region at once (the three take a shared range together), one re-fit."""
        self._syncing = True
        try:
            for region in self.regions:
                region.setRegion((float(log2_a_min), float(log2_a_max)))
        finally:
            self._syncing = False
        self._refit()

    def set_scale_window(self, log2_a_min: float, log2_a_max: float) -> None:
        self._set_regions(log2_a_min, log2_a_max)
        self._publish_range(float(log2_a_min), float(log2_a_max))

    _apply_scale_window = _set_regions

    # -- ui ---------------------------------------------------------------------------------
    def _build_ui(self, lo: float, hi: float) -> None:
        from dynamix.shell.window_fit import fit_to_screen, remember_geometry

        layout = QtWidgets.QVBoxLayout(self)
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel("Set"))
        self.set_combo = QtWidgets.QComboBox()
        self.set_combo.addItems(list(self._sets))
        tip_sample_sets(self.set_combo)
        self.set_combo.currentIndexChanged.connect(lambda _i: self._refit())
        controls.addWidget(self.set_combo)
        controls.addWidget(QtWidgets.QLabel("Frame"))
        self.frame_combo = QtWidgets.QComboBox()
        self.frame_combo.addItems(["original", "integrated"])
        self.frame_combo.setEnabled(bool(self._gamma))
        self.frame_combo.setToolTip(f"lift η = {self._gamma:g}: the original frame takes η out of c₁"
                                    if self._gamma else "lift η = 0: both frames coincide")
        self.frame_combo.currentIndexChanged.connect(lambda _i: self._refit())
        controls.addWidget(self.frame_combo)
        self.sync_check = QtWidgets.QCheckBox("sync ranges")
        self.sync_check.setChecked(True)
        self.sync_check.toggled.connect(self._on_sync_toggled)
        controls.addWidget(self.sync_check)
        controls.addWidget(self._make_follow_check())
        controls.addStretch(1)
        layout.addLayout(controls)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground(current().ground)
        layout.addWidget(self._glw, 1)
        band = pg.mkColor(current().amber)
        band.setAlpha(28)
        self.plots, self.regions, self.labels = {}, [], {}
        self._points, self._lines = {}, {}
        for m in ORDERS:
            plot = self._glw.addPlot(row=(m - 1) // 2, col=(m - 1) % 2, viewBox=WheelAxisViewBox())
            plot.setLabel("bottom", "log₂ a")
            plot.setLabel("left", _NAMES[m])
            plot.getAxis("left").enableAutoSIPrefix(False)
            if self._physical is not None:
                plot.setAxisItems({"top": PhysicalAxis(self._physical)})
                plot.showAxis("top")
            region = pg.LinearRegionItem(values=(lo, hi), orientation="vertical", brush=pg.mkBrush(band),
                                         pen=pg.mkPen(current().amber))
            region.setBounds(self._span)
            region.sigRegionChanged.connect(lambda _r, m=m: self._on_region(m))
            plot.addItem(region)
            self._points[m] = pg.PlotDataItem(pen=None, symbol="o", symbolSize=6, symbolPen=None,
                                              symbolBrush=current().ink)
            self._lines[m] = pg.PlotDataItem(pen=pg.mkPen(current().amber, style=QtCore.Qt.DashLine, width=1.6))
            plot.addItem(self._points[m])
            plot.addItem(self._lines[m])
            label = pg.LabelItem(justify="left")
            self._glw.addItem(label, row=(m - 1) // 2 + 2, col=(m - 1) % 2)
            self.plots[m], self.labels[m] = plot, label
            self.regions.append(region)
        # The readouts sit under their panels, no taller than a line.
        for row in (2, 3):
            self._glw.ci.layout.setRowStretchFactor(row, 0)
        for row in (0, 1):
            self._glw.ci.layout.setRowStretchFactor(row, 1)
        self.readout = QtWidgets.QLabel("")
        self.readout.setProperty("reading", "true")
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        # Below the readout, on a row of its own: it adds no width to the controls row.
        from dynamix.shell.spectra_board import ReplaceButton

        self.send_button = QtWidgets.QPushButton("Pin on Spectra")
        self.send_button.clicked.connect(lambda _c=False: self.send_to_board())
        self.replace_button = ReplaceButton(self, "cumulant", self.send_to_board, "cumulant spectrum", self.send_button,
                                            table=lambda w: w.set_combo.currentText())
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.setToolTip("These plots as a PNG, with a record naming the cumulants and their ranges")
        self.export_button.clicked.connect(lambda _c=False: self._export_figure())
        sending = QtWidgets.QHBoxLayout()
        sending.addStretch(1)
        sending.addWidget(self.send_button)
        sending.addWidget(self.replace_button)
        sending.addWidget(self.export_button)
        layout.addLayout(sending)
        fit_to_screen(self, 1000, 760)
        remember_geometry(self, "log_cumulants")

    # -- the fit ----------------------------------------------------------------------------
    def _rows(self) -> np.ndarray:
        """``(4, n_scales)``: the cumulants of ln ℓ per scale of the chosen set."""
        name = self.set_combo.currentText()
        if name not in self._moments:
            self._moments[name] = spectra.ln_moments(self._sets[name]["mods"])
        return self._moments[name]

    def _on_sync_toggled(self, on: bool) -> None:
        if on:
            self._on_region(1)

    def _on_region(self, m: int) -> None:
        if self._syncing:
            return
        if self.sync_check.isChecked():
            self._syncing = True
            lo, hi = self.regions[m - 1].getRegion()
            for region in self.regions:
                if region is not self.regions[m - 1]:
                    region.setRegion((lo, hi))
            self._syncing = False
        self._refit()
        self._publish_range(*self.regions[m - 1].getRegion())

    def _refit(self) -> None:
        C, scales = self._rows(), np.asarray(self._sets[self.set_combo.currentText()]["scales"], dtype=np.float64)
        log2_s = np.log2(scales)
        frame = self.frame_combo.currentText()
        cums: dict = {"sigma": {}, "r2": {}, "n": {}, "range": {}}
        for m in ORDERS:
            lo, hi = sorted(float(v) for v in self.regions[m - 1].getRegion())
            reg = spectra.cumulant_regression(C, scales, lo, hi, m)
            c = reg["c"] - (self._gamma if m == 1 and frame == "original" else 0.0)
            cums[f"c{m}"], cums["sigma"][m], cums["r2"][m], cums["n"][m] = c, reg["sigma"], reg["r2"], reg["n"]
            cums["range"][m] = (lo, hi)
            ok = np.isfinite(C[m - 1])
            self._points[m].setData(log2_s[ok], C[m - 1][ok])
            if np.isfinite(reg["slope"]):
                x = np.array([lo, hi])
                self._lines[m].setData(x, reg["intercept"] + reg["slope"] * x * np.log(2.0))
            else:
                self._lines[m].setData([], [])
            self.labels[m].setText(self._label(m, c, reg))
        label = self.set_combo.currentText()
        q = Q_GRID
        tau = spectra.cumulant_tau(cums, q, c0=self._d)
        c1, c2, c3, c4 = (cums[f"c{m}"] for m in ORDERS)          # an order without a fit: no expansion
        h = c1 + c2 * q + c3 * q ** 2 / 2.0 + c4 * q ** 3 / 6.0
        name = f"{self._source} · {label}, log-cumulants" if self._source else f"{label}, log-cumulants"
        self._fit = {"name": name, "kind": "log-cumulants",
                     "set": label, "cumulants": cums, "frame": frame, "gamma": self._gamma,
                     "q": q, "tau": tau, "h": h, "D": q * h - tau, "cq": spectra.cumulant_heat(cums, q)}
        parts = [f"{label} · " + " · ".join(f"c{_SUB[m]} = {cums[f'c{m}']:+.4f}" for m in ORDERS),
                 f"c₂ (Arneodo) = −c₂ = {spectra.arneodo_cumulants(cums)['c2']:+.4f}"]
        if self._gamma:
            parts.append(f"lift η = {self._gamma:g}, {frame} frame")
        self.readout.setText(" · ".join(parts) + f"\n{spectra.CUMULANT_CONVENTION}, c₀ = {self._d:g}")
        self.fitChanged.emit(self._fit)

    def spectrum(self):
        """The producer protocol (spec 48): the cumulant-expansion spectrum with its τ(q); the
        scale window is the orders' common range when they share one, every order's in the
        settings; None before a fit."""
        from dynamix.shell.spectra_board import from_fit

        fit = self._fit
        if fit is None:
            return None
        ranges = fit["cumulants"]["range"]
        window = ranges[1] if len(set(ranges.values())) == 1 else None
        settings = {"frame": fit["frame"], "gamma": fit["gamma"], "ranges": {str(m): r for m, r in ranges.items()}}
        return from_fit(self, fit, "cumulant", scale_window=window, table=fit["set"], settings=settings)

    def send_to_board(self, replace: bool = False) -> bool:
        """The cumulant-expansion spectrum pinned on Spectra; with ``replace``, in place of the
        one this window pinned last."""
        from dynamix.shell.spectra_board import send

        if self._fit is None:
            return send(self, None, "no cumulant spectrum to pin")
        return send(self, self.spectrum(), "the cumulant expansion has no finite D(h)", replace=replace)

    # -- the exported figure ------------------------------------------------------------------
    def _export_figure(self) -> None:
        from dynamix.shell.spectra_board import ancestor_with

        main = ancestor_with(self.parentWidget(), "_export_comparison_figure")
        if main is not None:
            main._export_comparison_figure(self, "log_cumulants")

    def figure_record(self) -> dict:
        """What an exported figure records: the panels' axes, the set, the frame with the lift η,
        whether the ranges move together, each order's fit range in log₂ a, c₁ … c₄ with their σ,
        R² and level counts, the sign they follow and Arneodo's values."""
        from dynamix.model.spectra_board import plain

        cums = (self._fit or {}).get("cumulants") or {}
        return plain({"window": "log_cumulants", "source": self._source,
                      "panels": [{"x": self.plots[m].getAxis("bottom").labelText,
                                  "y": self.plots[m].getAxis("left").labelText} for m in ORDERS],
                      "set": self.set_combo.currentText(), "frame": self.frame_combo.currentText(),
                      "eta": self._gamma, "sync_ranges": self.sync_check.isChecked(), "ranges": cums.get("range"),
                      "cumulants": {k: cums.get(k) for k in ("c1", "c2", "c3", "c4", "sigma", "r2", "n")},
                      "cumulant_sign": spectra.CUMULANT_SIGN,
                      "arneodo": spectra.arneodo_cumulants(cums) if cums else None})

    @staticmethod
    def _label(m: int, c: float, reg: dict) -> str:
        if not np.isfinite(c):
            return f"c{_SUB[m]}: fewer than two levels in range"
        sigma = f" ± {reg['sigma']:.4f}" if np.isfinite(reg["sigma"]) else ""
        return f"c{_SUB[m]} = {c:+.4f}{sigma} · R² {reg['r2']:.3f} · N {reg['n']}"
