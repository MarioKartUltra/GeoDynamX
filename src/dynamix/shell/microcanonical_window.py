# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""Microcanonical spectra: the histogram and box-counting constructions in a window of their own
(spec 48 §3.3, the author's ruling that the microcanonical methods get their own window so they
reach Spectra only when sent).

Over a result's h-map: the histogram construction (eq. 21 at the resolution r₀, with Turiel
2006 eq. 39's binomial bars and the peak label), the per-scale histograms (Turiel 2008 test ii,
when the result carries them), the gradient histogram (GH, from the field) and the box-counting
across r (eq. 20, with the slopes' standard errors). The histogram can be pinned to the canonical
fit's D₀ when a construction window supplies it (:meth:`set_pin_d0`). Each construction has a
Pin and a Replace: nothing here arrives on Spectra by itself. :meth:`spectrum` is the producer
protocol of spec 48 §3.1; the Pin buttons use the board's adapters until every producer publishes
through the registry."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from dynamix.model.spectra import Spectrum
from dynamix.shell.multifractal_window import (
    LEADERS_METHODS,
    Q_COLD,
    Q_WARM,
    add_zero_lines,
)
from dynamix.shell.plot_zoom import zoom_plot
from dynamix.shell.spectra_board import (
    EQ39_SIGMAS,
    ERROR_BARS,
    ReplaceButton,
    ancestor_with,
    dh_view_range,
    from_fit,
    send,
    tool_identity,
)
from dynamix.shell.theme import current
from dynamix.shell.window_fit import (
    TOOL_WINDOW,
    WrappingLayout,
    fit_to_screen,
    remember_geometry,
    show_while_inactive,
)

__all__ = ["MicrocanonicalWindow"]


def _pin_button(what: str, slot) -> QtWidgets.QToolButton:
    button = QtWidgets.QToolButton()
    button.setText("Pin")
    button.setToolTip(f"Pin the {what} on Spectra; a pin identical to a pinned row updates it in place")
    button.clicked.connect(lambda _c=False: slot())
    return button


class MicrocanonicalWindow(QtWidgets.QDialog):
    """The microcanonical constructions over ``h_map``: ``scales`` (px, finest first) offer the
    r_min/L resolution, ``dh_curves`` are the per-scale ``(r_rel, h, D)`` curves a result carries,
    ``gh_field`` the field the gradient histogram reads, ``h_map_estimator`` and ``h_map_method``
    name the histogram (the punctual caveat, the GMWLP label over a leaders result)."""

    fitChanged = QtCore.Signal(object)

    def __init__(self, h_map, *, h_map_estimator: str = "", h_map_method: str = "", scales=None,
                 dh_curves=None, gh_field=None, source: str = "", parent=None) -> None:
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        self.setModal(False)
        self.setWindowTitle("Microcanonical spectra" + (f" — {source}" if source else ""))
        self._h_map = np.asarray(h_map)
        self._h_map_method = str(h_map_method or "")
        self._scales = np.asarray(scales, dtype=np.float64) if scales is not None else None
        self._dh_curves = list(dh_curves) if dh_curves else []
        self._gh_field = np.asarray(gh_field, dtype=np.float64) if gh_field is not None else None
        self._bins = 80
        self._r0_choice = "1/√N"
        self._hist: "tuple | None" = None
        self._hist_dD = None
        self._pin_d0: "float | None" = None
        self._scale_curves: list = []
        self._compute_hist()
        self._hist_label = "microcanonical histogram (eq. 21)"
        if self._h_map_method in LEADERS_METHODS:
            r0 = self._r0_rel() or 1.0 / np.sqrt(self._h_map.size)
            self._hist_label = (f"GMWLP histogram (Cardo & Corvalán; the leaders' local exponents, "
                                f"eq. 21 at r₀ = {r0:.2g})")
        if h_map_estimator == "punctual":
            self._hist_label += " — right limb unreliable (punctual estimator)"
        self._build_ui()
        self._update_hist_items()
        fit_to_screen(self, 900, 620)
        remember_geometry(self, "microcanonical_window")

    # -- the window ------------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        controls = WrappingLayout()
        controls.addWidget(QtWidgets.QLabel("bins"))
        self.bins_spin = QtWidgets.QSpinBox()
        self.bins_spin.setRange(10, 400)
        self.bins_spin.setValue(self._bins)
        self.bins_spin.valueChanged.connect(lambda _v: self._on_controls_changed())
        controls.addWidget(self.bins_spin)
        controls.addWidget(QtWidgets.QLabel("r₀"))
        self.r0_combo = QtWidgets.QComboBox()
        self.r0_combo.addItem("1/√N")
        if self._scales is not None and self._scales.size:
            self.r0_combo.addItem("r_min/L")
        self.r0_combo.currentTextChanged.connect(lambda _t: self._on_controls_changed())
        controls.addWidget(self.r0_combo)
        self.per_scale_check = QtWidgets.QCheckBox("per-scale histograms")
        self.per_scale_check.setEnabled(bool(self._dh_curves))
        self.per_scale_check.setToolTip("The construction at every resolution of the stack (Turiel 2008 test ii): "
                                        "on a multifractal the curves coincide")
        self.per_scale_check.toggled.connect(self._on_per_scale_toggled)
        controls.addWidget(self.per_scale_check)
        self.gh_check = QtWidgets.QCheckBox("gradient histogram (GH)")
        self.gh_check.setEnabled(self._gh_field is not None)
        self.gh_check.setToolTip("Turiel 2006's gradient histogram, the crude fast construction from the field")
        self.gh_check.toggled.connect(self._on_gh_toggled)
        controls.addWidget(self.gh_check)
        self.pin_check = QtWidgets.QCheckBox("pin peak to D₀ of the fit")
        self.pin_check.setEnabled(False)
        self.pin_check.setToolTip("Eq. 21 with the canonical fit's D₀ = −τ(0) in place of d, to compare shapes; "
                                  "enabled while a construction window supplies its fit")
        self.pin_check.toggled.connect(lambda _c: self._update_hist_items())
        controls.addWidget(self.pin_check)
        self.pin_hist_button = _pin_button("histogram construction", self.send_histogram)
        self.pin_hist_button.setEnabled(self._hist is not None)
        self.replace_hist_button = ReplaceButton(self, "histogram", self.send_histogram, "histogram construction",
                                                 self.pin_hist_button, table=MicrocanonicalWindow._pinned_table)
        self.replace_hist_button.watch(self.pin_check.toggled)
        controls.addWidget(self._row(QtWidgets.QLabel("histogram"), self.pin_hist_button, self.replace_hist_button))
        self.boxcount_check = QtWidgets.QCheckBox("box-counting across r (eq. 20)")
        self.boxcount_check.setToolTip("Eq. 20 across resolutions, no pinning: the level sets' box-counting "
                                       "dimensions, with the slopes' standard errors")
        self.boxcount_check.toggled.connect(self._on_boxcount_toggled)
        self.pin_box_button = _pin_button("box-counting construction", self.send_boxcount)
        self.replace_box_button = ReplaceButton(self, "boxcount", self.send_boxcount, "box-counting construction",
                                                self.pin_box_button)
        controls.addWidget(self._row(self.boxcount_check, self.pin_box_button, self.replace_box_button))
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.setToolTip("This plot as a PNG, with a record naming the constructions drawn")
        self.export_button.clicked.connect(lambda _c=False: self._export_figure())
        controls.addWidget(self.export_button)
        layout.addLayout(controls)

        self.plot = zoom_plot()
        self.plot.setLabel("bottom", "h")
        self.plot.setLabel("left", "D(h)")
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        add_zero_lines(self.plot)
        self.legend = self.plot.addLegend(offset=(10, 10))
        self._hist_err = pg.ErrorBarItem(pen=pg.mkPen(Q_COLD), beam=0.0)
        self.plot.addItem(self._hist_err)
        self._hist_curve = pg.PlotDataItem(pen=None, symbol="o", symbolSize=4, symbolPen=None, symbolBrush=Q_COLD)
        self.plot.addItem(self._hist_curve)
        self._gh_curve = pg.PlotDataItem(pen=None, symbol="d", symbolSize=5, symbolPen=None,
                                         symbolBrush=current().amber)
        self.plot.addItem(self._gh_curve)
        self._box_err = pg.ErrorBarItem(pen=pg.mkPen(Q_WARM), beam=0.0)
        self.plot.addItem(self._box_err)
        self._box_curve = pg.PlotDataItem(pen=None, symbol="s", symbolSize=4, symbolPen=None, symbolBrush=Q_WARM)
        self.plot.addItem(self._box_curve)
        self._peak_text = pg.TextItem(color=current().ink, anchor=(0.5, 1.2))
        self.plot.addItem(self._peak_text)
        layout.addWidget(self.plot, 1)

    @staticmethod
    def _row(*widgets) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        for w in widgets:
            lay.addWidget(w)
        return box

    # -- the histogram construction --------------------------------------------------------

    def _r0_rel(self) -> "float | None":
        """The resolution eq. 21 divides by: the paper's 1/√N, or the finest scale over the
        field's extent."""
        from dynamix.core.microcanonical import relative_scale

        if self._r0_choice == "r_min/L" and self._scales is not None and self._scales.size:
            r = relative_scale(float(self._scales[0]), self._h_map.shape)
            return r if 0.0 < r < 1.0 else None
        return None

    def _compute_hist(self) -> None:
        from dynamix.core.microcanonical import dh_histogram_errors

        h, D, dD, _counts = dh_histogram_errors(self._h_map, r0_rel=self._r0_rel(), n_bins=self._bins)
        self._hist = (h, D) if h.size else None
        self._hist_dD = dD if h.size else None

    def set_pin_d0(self, d0: "float | None") -> None:
        """The canonical fit's D₀ = −τ(0) the histogram's peak can be pinned to; None takes the
        pin away."""
        self._pin_d0 = None if d0 is None or not np.isfinite(d0) else float(d0)
        self.pin_check.setEnabled(self._pin_d0 is not None)
        if self._pin_d0 is None:
            self.pin_check.setChecked(False)
        self._update_hist_items()

    def _pin_shift(self) -> float:
        """Eq. 21 pinned to the fit's D₀ instead of d: a constant shift of the histogram curve;
        0 while the pin is off."""
        if self._pin_d0 is None or not self.pin_check.isChecked():
            return 0.0
        return self._pin_d0 - 2.0

    def _pinned_table(self) -> "str | None":
        return "pinned" if self.pin_check.isChecked() else None

    def _update_hist_items(self) -> None:
        if self._hist is None:
            self._hist_curve.setData([], [])
            self._hist_err.setData(x=np.zeros(0), y=np.zeros(0), height=np.zeros(0))
            self._peak_text.setText("")
            self._sync_legend()
            return
        h, D = self._hist
        shift = self._pin_shift()
        self._hist_curve.setData(h, D + shift)
        height = np.where(np.isfinite(self._hist_dD), 2.0 * self._hist_dD, 0.0)
        self._hist_err.setData(x=h, y=np.where(np.isfinite(D), D + shift, 0.0), height=height)
        finite = np.isfinite(D)
        if finite.any():
            i = int(np.nanargmax(np.where(finite, D, -np.inf)))
            self._peak_text.setPos(float(h[i]), float(D[i] + shift))
            self._peak_text.setText(f"h*={h[i]:.3f}  D*={D[i] + shift:.3f}")
        self._sync_legend()
        self.fitChanged.emit(self.current_fit())

    def _hist_curve_name(self) -> str:
        shift = self._pin_shift()
        return self._hist_label + (f" — pinned to D₀ = {2.0 + shift:.2f}" if shift else "")

    def _boxcount(self) -> tuple:
        """Eq. 20 across r over the h-map, on coarser bins than the histogram's: a thin bin is
        a sparse set below its spacing."""
        from dynamix.core.microcanonical import box_counting_spectrum

        return box_counting_spectrum(self._h_map, n_bins=max(8, self._bins // 4))

    def _on_boxcount_toggled(self, checked: bool) -> None:
        if not checked:
            self._box_curve.setData([], [])
            self._box_err.setData(x=np.zeros(0), y=np.zeros(0), height=np.zeros(0))
            self._sync_legend()
            return
        h, D, dD = self._boxcount()
        self._box_curve.setData(h, D)
        self._box_err.setData(x=h, y=np.where(np.isfinite(D), D, 0.0), height=np.where(np.isfinite(dD), 2.0 * dD, 0.0))
        self._sync_legend()

    def _on_controls_changed(self) -> None:
        self._bins = int(self.bins_spin.value())
        self._r0_choice = self.r0_combo.currentText()
        self._compute_hist()
        self._update_hist_items()
        self.pin_hist_button.setEnabled(self._hist is not None)
        if self.gh_check.isChecked():
            self._on_gh_toggled(True)
        if self.boxcount_check.isChecked():
            self._on_boxcount_toggled(True)

    def _on_per_scale_toggled(self, checked: bool) -> None:
        if checked and not self._scale_curves:
            n = max(len(self._dh_curves), 1)
            for i, (_r_rel, h, D) in enumerate(self._dh_curves):
                colour = pg.mkColor(Q_COLD)
                colour.setAlpha(70 + int(150 * i / n))
                curve = pg.PlotDataItem(h, D, pen=pg.mkPen(colour, width=1.0), connect="finite")
                self.plot.addItem(curve)
                self._scale_curves.append(curve)
        for curve in self._scale_curves:
            curve.setVisible(bool(checked))
        self._sync_legend()

    def _on_gh_toggled(self, checked: bool) -> None:
        if not checked or self._gh_field is None:
            self._gh_curve.setData([], [])
            self._sync_legend()
            return
        from dynamix.core.microcanonical import gradient_histogram_spectrum

        h, D, _dD = gradient_histogram_spectrum(self._gh_field, r0_rel=self._r0_rel(), n_bins=self._bins)
        self._gh_curve.setData(h, D)
        self._sync_legend()

    @staticmethod
    def _drawn(item) -> bool:
        x = getattr(item, "xData", None)
        return item.isVisible() and x is not None and len(x) > 0

    def _sync_legend(self) -> None:
        self.legend.clear()
        entries = [(self._hist_curve, self._hist_curve_name()), (self._gh_curve, "gradient histogram (GH)"),
                   (self._box_curve, "box-counting across r (eq. 20)")]
        entries += [(curve, f"histogram at r = {r:.3g} L")
                    for curve, (r, _h, _D) in zip(self._scale_curves, self._dh_curves)]
        for item, name in entries:
            if self._drawn(item):
                self.legend.addItem(item, name)

    # -- the producers ---------------------------------------------------------------------

    def current_fit(self) -> "dict | None":
        """The histogram construction as drawn: ``{"name", "h", "D", "D_err"}``, or None."""
        if self._hist is None:
            return None
        h, D = self._hist
        return {"name": self._hist_curve_name(), "h": h, "D": D + self._pin_shift(), "D_err": self._hist_dD,
                "valid": bool(np.isfinite(D).any())}

    def _settings(self) -> dict:
        return {"bins": self._bins, "r0": self._r0_choice, "pin_to_D0": bool(self.pin_check.isChecked()),
                **({"D0": self._pin_d0} if self.pin_check.isChecked() and self._pin_d0 is not None else {})}

    def spectrum(self, which: str = "histogram") -> "Spectrum | None":
        """The producer protocol: the histogram construction (eq. 21, its bars one binomial σ)
        or the box-counting construction (eq. 20, its slopes' standard errors) as a
        :class:`~dynamix.model.spectra.Spectrum`; None when there is none."""
        origin = tool_identity(self)
        layer = origin.get("layer") or ""
        if which == "boxcount":
            h, D, dD = self._boxcount()
            name = "box-counting across r (eq. 20)"
            kind, settings = "boxcount", {"bins": max(8, self._bins // 4)}
        else:
            if self._hist is None:
                return None
            h, D = self._hist
            D, dD = D + self._pin_shift(), self._hist_dD / EQ39_SIGMAS
            name, kind, settings = self._hist_curve_name(), "histogram", self._settings()
        if not np.isfinite(D).any():
            return None
        err_kind, err_method = ERROR_BARS[kind]
        full_name = f"{name} · {layer}" if layer and layer not in name else name
        return Spectrum(name=full_name, full_name=full_name, kind=kind, h=h, D=D, dD=dD, err_kind=err_kind,
                        err_method=err_method,
                        identity={"tool": origin, "scale_window": None, "fit_mode": None,
                                  "table": self._pinned_table() if kind == "histogram" else None,
                                  "settings": settings},
                        producer={"window": type(self).__name__, "tool": origin,
                                  "table": self._pinned_table() if kind == "histogram" else None})

    def send_histogram(self, replace: bool = False) -> bool:
        """The histogram construction pinned on Spectra; with ``replace``, in place of the one
        this window pinned last."""
        if self._hist is None:
            return send(self, None, "no histogram construction to pin")
        h, D = self._hist
        entry = from_fit(self, {"name": self._hist_curve_name(), "h": h, "D": D + self._pin_shift(),
                                "D_err": self._hist_dD}, "histogram",
                         table=self._pinned_table(), settings=self._settings())
        return send(self, entry, "the histogram construction has no finite D(h)", replace=replace)

    def send_boxcount(self, replace: bool = False) -> bool:
        """The box-counting construction pinned on Spectra, with its slopes' standard errors."""
        h, D, dD = self._boxcount()
        entry = from_fit(self, {"name": "box-counting across r (eq. 20)", "h": h, "D": D, "D_err": dD},
                         "boxcount", settings={"bins": max(8, self._bins // 4)})
        return send(self, entry, "the box-counting construction has no finite D(h)", replace=replace)

    # -- export ----------------------------------------------------------------------------

    @property
    def _glw(self) -> QtWidgets.QWidget:
        return self.plot

    def figure_record(self) -> dict:
        """What an exported figure records: the range on show and the constructions drawn with
        their settings."""
        drawn = [name for item, name in ((self._hist_curve, "histogram"), (self._gh_curve, "gradient histogram"),
                                         (self._box_curve, "box-counting")) if self._drawn(item)]
        return {"window": "microcanonical", "range": dh_view_range(self.plot), "constructions": drawn,
                "settings": self._settings(), "histogram": self._hist_curve_name() if self._hist else None}

    def _export_figure(self) -> None:
        main = ancestor_with(self.parentWidget(), "_export_comparison_figure")
        if main is not None:
            main._export_comparison_figure(self, "microcanonical")
