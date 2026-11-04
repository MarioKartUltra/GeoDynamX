# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""SpectrumWindow: the singularity-spectrum CONSTRUCTION window.

A non-modal ``Qt.Window`` sibling of :class:`~dynamix.shell.multifractal_window.
MultifractalWindow`, showing HOW a D(h) is constructed, three ways on one panel:

- **Canonical (Arneodo direct)** -- the parametric (h(q), D(q)) points from
  :func:`dynamix.core.spectra.fit_spectra` over the hd tables, with propagated error bars. The
  Arneodo route never differentiates a fitted tau: it fits the three partition-function families
  and reads D(h) parametrically. This is the construction of
  record; everything else on the panel is commentary on it.
- **Legendre hull of the fitted tau(q)** -- :func:`~dynamix.core.spectra.legendre_dh`, an
  OPTIONAL dashed overlay: hull-only by theorem, so
  where it departs from the canonical points is exactly the tau-kink / phase-transition tell
  (Touchette-Beck 2006 Thm 2-4; the generalized Gaussian ensemble that would RESOLVE the
  ambiguity is a designed follow-up, not this overlay).
- **Microcanonical histogram (eq. 21)** -- :func:`dynamix.core.microcanonical.dh_histogram`
  over an ``h_map``-bearing result, when one is supplied. Labeled "microcanonical", never
  "Legendre" (the naming law). When the h-map came from the ``punctual`` estimator its label
  carries the Pont-2006 right-limb caveat: the single-scale estimator linearizes the right
  tail; only multiscale methods resolve it.

**Chain grouping (the cell-52 port).** When the result's ``chains`` ride along, the grouping
strip classifies the chain population dominant / non-dominant through the partition function's
tilted measure (:mod:`dynamix.core.chain_groups`) and -- behind its own checkbox, the workbook's
own gating for the expensive half -- overlays the two subsets' canonical D(h) alongside the
all-chains one (the three-spectra overlay). Subset tables delegate to ``wtmm_ebsd`` and are
membership-memoized, so repeated gestures are dict hits. ``groupingChanged`` broadcasts the
boolean membership for any future canvas highlight (not wired tonight -- the selection-layer
regression history says that wiring is a decision, not a default).

**Precompute posture.** Everything a gesture touches is a cached-table mask + polyfit
(fit window, q, table, eta), a vectorized softmax (classification), or a memoized delegation
(subset tables). Nothing here ever recomputes WTMM or an h-map; the histogram is computed once
at construction. The scale window can also be DRIVEN by an open MultifractalWindow
(``set_scale_window`` -- main_window connects the fitter's ``scaleWindowChanged``), the
workbook's cell-49-inherits-cell-47 coupling.

**Spectra (spec 48).** The construction compares nothing of its own: its canonical points are its
live row on the Spectra window, pinned there by its Pin button (with the tangent at q_c when asked), and
"Send landed results…" fits the other layers' landed tables under this window's settings and pins them.
Three panels, τ(q), h(q) and c(q), sit beside D(h) as the construction's own view of its tables.

**Lifecycle** is main_window's, the SkeletonDialog pattern: fresh window per click, previous
one closed first, parented to the main window.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from dynamix.core import chain_groups, spectra
from dynamix.model.spectra_board import plain
from dynamix.shell.multifractal_window import (Q_COLD, Q_WARM, TABLE_CHOICES,
                                                WheelAxisViewBox, add_zero_lines)
from dynamix.shell.spectra_board import (ReplaceButton, ancestor_with, dh_view_range,
                                         from_fit, kind_of_method, send, send_landed)
from dynamix.shell.theme import current
from dynamix.shell.window_fit import WrappingLayout, TOOL_WINDOW, show_while_inactive

__all__ = ["SpectrumWindow"]


def _tangent_html(intercept: float, q_c: float) -> str:
    """The tangent's label: its intercept at h = 0 is −τ(q), and q_c carries a subscript."""
    from dynamix.shell.theme import current
    import pyqtgraph as pg
    colour = pg.mkColor(current().ink_muted).name()
    return (f'<span style="color: {colour}">−τ(q) = {intercept:.3f} · q<sub>crit</sub> = {q_c:g}</span>')

#: Human labels for the membership rules, in ``chain_groups.MODES`` order (cell 52's dropdown).
MODE_LABELS = ("Top percentile", "log|M|^q at scale", "log|M|^q on sup (all scales)")


_WrappingLayout = WrappingLayout      # the construction window's rows, from window_fit

def _row(*widgets) -> QtWidgets.QWidget:
    """``widgets`` side by side as one item of a wrapping strip."""
    row = QtWidgets.QWidget()
    box = QtWidgets.QHBoxLayout(row)
    box.setContentsMargins(0, 0, 0, 0)
    box.setSpacing(4)
    for widget in widgets:
        box.addWidget(widget)
    return row


class SpectrumWindow(QtWidgets.QDialog):
    """D(h) construction: canonical points, optional Legendre hull, the kink geometry and the
    dominant/non-dominant chain-group overlay; its canonical points are its live row on Spectra."""

    #: The latest dominant/non-dominant membership (bool per chain), emitted on every change.
    groupingChanged = QtCore.Signal(object)
    #: The canonical fit refit (spec 48): the main window publishes the construction's live row.
    fitChanged = QtCore.Signal(object)

    def __init__(self, hd_std: "dict | None" = None, hd_cmax: "dict | None" = None, *,
                 chains: "list | None" = None, scales=None,
                 h_map_method: str = "", eta_seed: float = 0.0,
                 forward_note: str = "", min_chain_len: int = 2,
                 log2_L: "float | None" = None, parent=None, all_tables=None,
                 filter_note: str = "",
                 source: str = "canonical (Arneodo direct)", kind: str = "partition",
                 tables: "dict | None" = None, sources=None):
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        #: Other layers' landed results, each a dict with ``name`` and ``hd_std``/``hd_cmax``
        #: and/or ``dh_hist``: listed by "Send landed results…".
        self._landed = [dict(s) for s in (sources or [])]
        self._h_map_method = str(h_map_method or "")
        #: What the canonical points are: the WTMM's direct construction, or the moment route.
        self._source = str(source)
        self._kind = str(kind or "partition")
        #: One table under two names (the moment route), or one named table: the choice means
        #: nothing and is hidden.
        self._one_table = (len(tables) == 1 if tables
                           else hd_std is not None and hd_std is hd_cmax)
        #: The legend lists what is drawn: (item, name) pairs synced after every change.
        self._legend_entries: list = []
        self._in_legend: dict = {}
        self.setModal(False)
        self.setWindowTitle("Singularity spectrum — construction")
        #: ``(hd_std, hd_cmax)`` over EVERY chain of the transform when the tables given are
        #: over the rack's filtered chains, with the note that says so; None when they are the same.
        self._all_tables = tuple(all_tables) if all_tables is not None else None
        self._filter_note = str(filter_note)
        if self._filter_note:
            self.setWindowTitle(self.windowTitle() + f" — {self._filter_note}")
        self.all_chains_check = None

        if hd_std is None or hd_cmax is None:
            raise ValueError("SpectrumWindow needs the partition tables (hd_std AND hd_cmax); the "
                             "histogram and box-counting constructions live in the Microcanonical spectra window")
        self._hd_by_choice = (dict(tables) if tables else
                              {"sup (cmax)": hd_cmax, "no-sup (std)": hd_std}      # TABLE_CHOICES order
                              if hd_std is not None and hd_cmax is not None else None)
        self._filtered_tables = (hd_std, hd_cmax)
        self._chains = chains if chains else None
        #: The focus anchor -- log2 of the field extent (Mukli Eq. 7); None disables the
        #: focus fit modes (the anchor is the SIGNAL LENGTH, unknowable from tables alone).
        self._log2_L = float(log2_L) if log2_L is not None else None
        self._scales = np.asarray(scales, dtype=np.float64) if scales is not None else None
        self._min_chain_len = int(min_chain_len)
        self._fit: dict | None = None
        self._grouping: "np.ndarray | None" = None

        self._build_ui(eta_seed, forward_note)
        self._recompute()

    # -- public -----------------------------------------------------------------------------
    def current_fit(self) -> dict | None:
        """The latest full-q :func:`~dynamix.core.spectra.fit_spectra` result (None when the
        window is histogram-only)."""
        return self._fit

    def fit_mode(self) -> str:
        """The fit mode as :func:`dynamix.core.spectra.fit_spectra` names it."""
        return {"naive": "naive", "fixed focus": "fixed_focus",
                "focus": "focus"}[self._fitmode_combo.currentText()]

    def _table_key(self) -> str:
        """The table the construction reads: ``std`` or ``cmax``, or a named table's name."""
        text = self._table_combo.currentText()
        return {"no-sup (std)": "std", "sup (cmax)": "cmax"}.get(text, text)

    def _fit_settings(self) -> dict:
        return {"eta": float(self._eta_spin.value()), "frame": self._frame_combo.currentText(),
                "all_chains": bool(self.all_chains_check is not None and self.all_chains_check.isChecked())}

    def send_landed_results(self, names=None) -> int:
        """Send the other layers' landed results named in ``names`` (asked in a list when None),
        fitted under this window's scale window, fit mode, η, frame and table. Returns how many
        spectra were sent."""
        lo, hi = self._scale_window()
        return send_landed(self, self._landed, names, lo=lo, hi=hi, mode=self.fit_mode(),
                           eta=float(self._eta_spin.value()), frame=self._frame_combo.currentText(),
                           log2_L=self._log2_L, table=self._table_key(), settings=self._fit_settings())

    def spectrum(self, with_tangent: "bool | None" = None):
        """The producer protocol (spec 48): the canonical points, every q row with the error bars
        D(h) draws (the fit's standard errors over the scale window), τ(q), and the tangent at q_c
        when ``with_tangent`` (the "with tangent" box by default); None without a fit."""
        if self._fit is None:
            return None
        if with_tangent is None:
            with_tangent = self.with_tangent_check.isChecked()
        name = self._source if self._one_table else f"{self._source} · {self._table_combo.currentText()}"
        return from_fit(self, {**self._fit, "name": name}, kind_of_method(self._h_map_method),
                        scale_window=self._scale_window(), fit_mode=self.fit_mode(), table=self._table_key(),
                        settings=self._fit_settings(), tangent=self._tangent_now() if with_tangent else None)

    def send_primary(self, with_tangent: "bool | None" = None, replace: bool = False) -> bool:
        """The canonical points pinned on Spectra; with ``replace``, in place of the canonical
        points this window pinned last."""
        if self._fit is None:
            return send(self, None, "no canonical points to pin")
        return send(self, self.spectrum(with_tangent), "no finite D(h) to pin", replace=replace)

    def _export_figure(self) -> None:
        main = ancestor_with(self.parentWidget(), "_export_comparison_figure")
        if main is not None:
            main._export_comparison_figure(self, "dh_comparison")

    def drawn_fit(self) -> "dict | None":
        """The construction's canonical points as a figure record names them: the name and kind,
        the scale window, the fit mode, the table, the settings, its error bars and the tangent
        drawn on D(h); None for a histogram-only window."""
        if self._fit is None:
            return None
        tangent = self._tangent_now()
        return plain({"name": self._source, "kind": kind_of_method(self._h_map_method),
                      "scale_window": list(self._scale_window()), "fit_mode": self.fit_mode(),
                      "table": self._table_key(), "settings": self._fit_settings(), "errors": True,
                      "tangent": tangent})

    def figure_record(self) -> dict:
        """What an exported figure of this window records: the D(h) range on show, the
        construction's own canonical fit and every spectrum drawn from the D(h) comparison."""
        return {"view": "D(h) construction", "view_range": dh_view_range(self._plot),
                "fit": self.drawn_fit()}

    def current_grouping(self) -> "np.ndarray | None":
        """The latest dominant/non-dominant membership, or None without chains."""
        return self._grouping

    def broadcast_grouping(self) -> None:
        """Emit :attr:`groupingChanged` with the current membership while the strip's "Select on
        views" box is checked -- a no-op without chains or with the box off."""
        if self._grouping is not None and self.select_views_check.isChecked():
            self.groupingChanged.emit(self._grouping)

    def _on_all_chains_toggled(self, checked: bool) -> None:
        std, cmax = self._all_tables if checked else self._filtered_tables
        self._hd_by_choice = {"sup (cmax)": cmax, "no-sup (std)": std}
        self._recompute()

    def set_frame(self, text: str) -> None:
        """Follow the fitter's frame (``original`` / ``integrated``)."""
        if text in ("original", "integrated"):
            self._frame_combo.setCurrentText(text)

    def set_fit_mode(self, text: str) -> None:
        """Follow the fitter's fit mode (``naive`` / ``fixed focus`` / ``focus``); ignored
        when the focus modes are unavailable here."""
        if text in ("naive", "fixed focus", "focus") and self._fitmode_combo.isEnabled():
            self._fitmode_combo.setCurrentText(text)

    def set_scale_window(self, log2_a_min: float, log2_a_max: float) -> None:
        """Programmatic fit-window set -- the fitter-window coupling channel."""
        if self._hd_by_choice is None:
            return
        for spin, value in ((self._lo_spin, log2_a_min), (self._hi_spin, log2_a_max)):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        self._recompute()

    # -- construction -----------------------------------------------------------------------
    def _current_hd(self) -> "dict | None":
        if self._hd_by_choice is None:
            return None
        return self._hd_by_choice[self._table_combo.currentText()]

    def _build_ui(self, eta_seed: float, forward_note: str) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        has_hd = self._hd_by_choice is not None

        controls = _WrappingLayout()
        self._table_label = QtWidgets.QLabel("Table")
        controls.addWidget(self._table_label)
        self._table_combo = QtWidgets.QComboBox()
        self._table_combo.addItems(list(self._hd_by_choice) if self._hd_by_choice else list(TABLE_CHOICES))
        self._table_combo.currentTextChanged.connect(lambda _t: self._recompute())
        controls.addWidget(self._table_combo)
        for w in (self._table_label, self._table_combo):
            w.setVisible(not self._one_table)
        if self._all_tables is not None and self._hd_by_choice is not None:
            # The rack's filters narrowed the chains: the tables are over the survivors; this
            # switch shows the whole transform's instead.
            self.all_chains_check = QtWidgets.QCheckBox("all chains")
            self.all_chains_check.setToolTip(self._filter_note)
            self.all_chains_check.toggled.connect(self._on_all_chains_toggled)
            controls.addWidget(self.all_chains_check)

        # Focus regression (Schadner/Mukli -- core/spectra.focus_regression):
        # joint fit of every q through one focus. The readout is the honesty display the
        # method demands: branch, x-hat_0, and Delta-h naive vs focus SIDE BY SIDE -- the
        # estimator buys valid spectra by narrowing Delta-h (bias ~ 1/|xi|), and the reader
        # must see the price.
        controls.addWidget(QtWidgets.QLabel("Fit"))
        self._fitmode_combo = QtWidgets.QComboBox()
        self._fitmode_combo.addItems(["naive", "fixed focus", "focus"])
        if self._log2_L is None:
            self._fitmode_combo.setEnabled(False)
            self._fitmode_combo.setToolTip(
                "focus fitting needs the field extent (log2 L) -- open from a computed result")
        self._fitmode_combo.currentTextChanged.connect(lambda _t: self._recompute())
        controls.addWidget(self._fitmode_combo)
        self._focus_readout = QtWidgets.QLabel("")
        self._focus_readout.setWordWrap(True)
        controls.addWidget(self._focus_readout)

        if has_hd:
            log2_s = np.asarray(self._current_hd()["log2_scales"], dtype=np.float64)
            lo0, hi0 = float(log2_s.min()), float(log2_s.max())
        else:
            lo0, hi0 = 0.0, 1.0
        controls.addWidget(QtWidgets.QLabel("log₂a"))
        self._lo_spin = QtWidgets.QDoubleSpinBox()
        self._hi_spin = QtWidgets.QDoubleSpinBox()
        for spin, seed in ((self._lo_spin, lo0), (self._hi_spin, hi0)):
            spin.setRange(lo0 - 1.0, hi0 + 1.0)
            spin.setSingleStep(0.25)
            spin.setDecimals(2)
            spin.setValue(seed)
            spin.valueChanged.connect(lambda _v: self._recompute())
            controls.addWidget(spin)

        controls.addWidget(QtWidgets.QLabel("η"))
        self._eta_spin = QtWidgets.QDoubleSpinBox()
        self._eta_spin.setRange(-5.0, 5.0)
        self._eta_spin.setSingleStep(0.1)
        self._eta_spin.setDecimals(2)
        self._eta_spin.setValue(eta_seed)
        self._eta_spin.valueChanged.connect(lambda _v: self._recompute())
        controls.addWidget(self._eta_spin)
        # The frame the exponents read in: original takes the η lift back out, integrated keeps it.
        self._frame_combo = QtWidgets.QComboBox()
        self._frame_combo.addItems(["original", "integrated"])
        self._frame_combo.currentTextChanged.connect(lambda _t: self._recompute())
        controls.addWidget(self._frame_combo)

        self._hull_check = QtWidgets.QCheckBox("D**(h), concave envelope (Legendre of τ)")
        self._hull_check.toggled.connect(lambda _c: self._recompute())
        controls.addWidget(self._hull_check)
        self._local_check = QtWidgets.QCheckBox("Legendre (local cubic, xsmurf)")
        self._local_check.setToolTip("xsmurf's legendre2: a cubic through the five τ(q) points around each q, "
                                     "h = its derivative there, D = q h − τ; a kink survives except within two "
                                     "steps of it")
        self._local_check.toggled.connect(lambda _c: self._recompute())
        controls.addWidget(self._local_check)
        # A nonconcave point has no supporting line (Touchette & Beck's point b): the kink
        # geometry can be left out.
        self._geometry_check = QtWidgets.QCheckBox("kink geometry (tangents at q_c, chord)")
        self._geometry_check.setChecked(True)
        self._geometry_check.setToolTip("The two one-sided tangents of τ at q_c and the envelope's chord across "
                                        "(h_l, h_h); leave them out where the kink is no phase transition, a "
                                        "nonconcave point admits no supporting line")
        self._geometry_check.toggled.connect(lambda _c: self._recompute())
        controls.addWidget(self._geometry_check)
        self.tangent_check = QtWidgets.QCheckBox("tangent at q_c")
        self.tangent_check.setChecked(True)
        self.tangent_check.setToolTip("The tangent to D(h) at the phase transition, at the convexity-loss q_c of "
                                      "the negative branch; off, no tangent is drawn")
        self.tangent_check.toggled.connect(lambda _c: self._update_tangent())
        controls.addWidget(self.tangent_check)
        # The canonical points frozen on the D(h) comparison, to compare with a later state.
        self.send_button = QtWidgets.QPushButton("Pin on Spectra")
        self.send_button.setToolTip("The canonical points with the error bars D(h) draws (the fit's standard "
                                    "errors over the scale window), pinned on Spectra")
        self.send_button.setEnabled(has_hd)
        self.send_button.clicked.connect(lambda _c=False: self.send_primary())
        controls.addWidget(self.send_button)
        self.replace_button = ReplaceButton(self, lambda w: kind_of_method(w._h_map_method), self.send_primary,
                                            "canonical points", self.send_button, table=SpectrumWindow._table_key)
        self.replace_button.watch(self._table_combo.currentTextChanged)
        controls.addWidget(self.replace_button)
        self.with_tangent_check = QtWidgets.QCheckBox("with tangent")
        self.with_tangent_check.setToolTip("Send the tangent at q_c drawn on D(h) with the points")
        self.with_tangent_check.setEnabled(has_hd)
        self.tangent_check.toggled.connect(lambda on: self.with_tangent_check.setEnabled(on and has_hd))
        controls.addWidget(self.with_tangent_check)
        self.send_landed_button = QtWidgets.QPushButton("Send landed results…")
        self.send_landed_button.setToolTip("Fit the other layers' landed results under this window's scale "
                                           "window, fit mode, η and frame, and send the chosen ones to the "
                                           "D(h) comparison")
        self.send_landed_button.setEnabled(bool(self._landed))
        self.send_landed_button.clicked.connect(lambda _c=False: self.send_landed_results())
        controls.addWidget(self.send_landed_button)
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.setToolTip("These plots as a PNG, with a record naming the construction")
        self.export_button.clicked.connect(lambda _c=False: self._export_figure())
        controls.addWidget(self.export_button)
        for w in (self._table_combo, self._lo_spin, self._hi_spin, self._eta_spin,
                  self._hull_check):
            w.setEnabled(has_hd)

        self._forward_label = QtWidgets.QLabel(forward_note)
        self._forward_label.setWordWrap(True)
        self._forward_label.setStyleSheet(f"color: {current().ink_muted};")
        controls.addWidget(self._forward_label)
        layout.addLayout(controls)

        # Grouping strip (cell 52): only when the chains AND the tables rode along -- subset
        # spectra need both the population and the q grid.
        self._group_controls: list[QtWidgets.QWidget] = []
        if self._chains is not None and has_hd and self._scales is not None:
            group = _WrappingLayout()
            group.addWidget(QtWidgets.QLabel("Group: scale"))
            # The chains' own scale ladder bounds the classification scale -- in a real result
            # it equals the tables' ladder, but the chains are the classification's authority.
            n_sc = int(self._scales.size)
            self._gscale_spin = QtWidgets.QSpinBox()
            self._gscale_spin.setRange(0, max(0, n_sc - 1))
            self._gscale_spin.setValue(n_sc // 2)
            group.addWidget(self._gscale_spin)
            group.addWidget(QtWidgets.QLabel("q"))
            self._gq_spin = QtWidgets.QDoubleSpinBox()
            self._gq_spin.setRange(-10.0, 10.0)
            self._gq_spin.setSingleStep(0.25)
            self._gq_spin.setValue(2.0)
            group.addWidget(self._gq_spin)
            self._gmode_combo = QtWidgets.QComboBox()
            self._gmode_combo.addItems(list(MODE_LABELS))
            group.addWidget(self._gmode_combo)
            group.addWidget(QtWidgets.QLabel("top %"))
            self._gpct_spin = QtWidgets.QDoubleSpinBox()
            self._gpct_spin.setRange(1.0, 100.0)
            self._gpct_spin.setValue(20.0)
            group.addWidget(self._gpct_spin)
            group.addWidget(QtWidgets.QLabel("log θ"))
            self._gthresh_spin = QtWidgets.QDoubleSpinBox()
            self._gthresh_spin.setRange(-50.0, 50.0)
            self._gthresh_spin.setValue(0.0)
            group.addWidget(self._gthresh_spin)
            self._gsup_check = QtWidgets.QCheckBox("classify on sup")
            group.addWidget(self._gsup_check)
            group.addWidget(QtWidgets.QLabel("min len"))
            self._gminlen_spin = QtWidgets.QSpinBox()
            self._gminlen_spin.setRange(1, 30)
            self._gminlen_spin.setValue(3)
            group.addWidget(self._gminlen_spin)
            #: The workbook's own gate on the expensive half (subset partition builds).
            self._gspectra_check = QtWidgets.QCheckBox("Group spectra")
            group.addWidget(self._gspectra_check)
            #: The dominant chains become the shared selection (the views colour them).
            self.select_views_check = QtWidgets.QCheckBox("Select on views")
            self.select_views_check.setChecked(True)
            group.addWidget(self.select_views_check)
            self._gcount_label = QtWidgets.QLabel("")
            self._gcount_label.setStyleSheet(f"color: {current().ink_muted};")
            group.addWidget(self._gcount_label)
            layout.addLayout(group)
            for w in (self._gscale_spin, self._gq_spin, self._gpct_spin, self._gthresh_spin,
                      self._gminlen_spin):
                w.valueChanged.connect(lambda _v: self._recompute())
            self._gmode_combo.currentIndexChanged.connect(lambda _i: self._recompute())
            self._gsup_check.toggled.connect(lambda _c: self._recompute())
            self._gspectra_check.toggled.connect(lambda _c: self._recompute())
            self.select_views_check.toggled.connect(lambda _c: self.broadcast_grouping())
            self._group_controls = [self._gscale_spin]

        # Beyond the hull (spec 15): the kink shading of τ(q). The Gaussian ensemble lives in
        # the Generalized spectrum tool (spec 48).
        self.kink_check = None
        if has_hd:
            beyond = _WrappingLayout()
            self.kink_check = QtWidgets.QCheckBox("kinks")
            self.kink_check.toggled.connect(lambda _c: self._recompute())
            beyond.addWidget(self.kink_check)
            layout.addLayout(beyond)

        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground(current().ground)
        layout.addWidget(self._glw, 1)
        # Four panels: τ(q) top left, D(h) top right, h(q) bottom left, c(q) bottom right.
        self._plot = self._glw.addPlot(row=0, col=1, viewBox=WheelAxisViewBox())   # wheel: x; Shift: y
        self._plot.setLabel("bottom", "h")
        self._plot.setLabel("left", "D(h)")
        self.method_plots = {}
        for name, ylabel, (row, col) in (("tau", "τ(q)", (0, 0)), ("h", "h(q)", (1, 0)),
                                         ("cq", "c(q) = −q² τ″", (1, 1))):
            plot = self._glw.addPlot(row=row, col=col, viewBox=WheelAxisViewBox())
            plot.setLabel("bottom", "q")
            plot.setLabel("left", ylabel)
            plot.getAxis("left").enableAutoSIPrefix(False)
            add_zero_lines(plot)
            self.method_plots[name] = plot
        self._plot.getAxis("bottom").enableAutoSIPrefix(False)
        self._legend = self._plot.addLegend(offset=(10, 10))
        add_zero_lines(self._plot)
        # The D(h) tangent at the phase transition off the current fit (the automatic q_c of
        # spectra.phase_transition_tangent), across the whole view; hidden while the negative
        # branch stays concave.
        self._tangent_line = pg.PlotDataItem(
            pen=pg.mkPen(current().ink_muted, style=QtCore.Qt.DashLine), connect="finite")
        self._tangent_marker = pg.ScatterPlotItem(size=7, pen=None, brush=current().ink_muted)
        self._tangent_label = pg.TextItem(anchor=(0, 1), color=current().ink_muted)
        for item in (self._tangent_line, self._tangent_marker, self._tangent_label):
            item.setVisible(False)
            # Out of the auto-range: the line spans the view, and a view that grew to hold its
            # ends would make it span a larger view, without end.
            self._plot.addItem(item, ignoreBounds=True)
        self._plot.getViewBox().sigXRangeChanged.connect(lambda *_a: self._update_tangent())
        # The window's own fit on the method panels, in the ink, under the published ones.
        self._own_items = {k: pg.PlotDataItem(pen=pg.mkPen(current().ink, width=1.6), connect="finite")
                           for k in ("tau", "h", "cq")}
        for k, item in self._own_items.items():
            self.method_plots[k].addItem(item)
        # Touchette & Beck 2006 Figs. 2 and 3: the two one-sided tangents of τ at q_c, slopes h_h
        # (left) and h_l (right), and on D(h) the envelope's chord of slope q_c across (h_l, h_h),
        # the open interval on which the spectrum lies below D**.
        muted = pg.mkPen(current().ink_muted, style=QtCore.Qt.DashLine)
        self._tangent_left = pg.PlotDataItem(pen=muted, connect="finite")
        self._tangent_right = pg.PlotDataItem(pen=muted, connect="finite")
        self._kink_label = pg.TextItem(anchor=(0, 1), color=current().ink_muted)
        for item in (self._tangent_left, self._tangent_right, self._kink_label):
            item.setVisible(False)
            self.method_plots["tau"].addItem(item, ignoreBounds=True)
        self._chord = pg.PlotDataItem(pen=pg.mkPen(current().ink_muted, style=QtCore.Qt.DashLine, width=2.4),
                                      symbol="o", symbolSize=7, symbolPen=None, symbolBrush=current().ink_muted,
                                      connect="finite")
        self._chord.setVisible(False)
        self._plot.addItem(self._chord, ignoreBounds=True)

        muted = pg.mkPen(current().ink_muted)
        self._d_line = pg.InfiniteLine(
            angle=0, pos=2.0, movable=False,
            pen=pg.mkPen(current().ink_muted, style=QtCore.Qt.DashLine))
        self._plot.addItem(self._d_line)
        self._canon_err = pg.ErrorBarItem(pen=muted, beam=0.01)
        self._plot.addItem(self._canon_err)
        # Items carry no name of their own: the legend lists what is drawn (_sync_legend).
        self._canon_curve = pg.PlotDataItem(
            pen=None, symbol="o", symbolSize=6, symbolPen=None,
            symbolBrush=current().ink)
        self._plot.addItem(self._canon_curve)
        self._hull_curve = pg.PlotDataItem(
            pen=pg.mkPen(Q_WARM, style=QtCore.Qt.DashLine, width=1.6), connect="finite")
        self._plot.addItem(self._hull_curve)
        self._local_curve = pg.PlotDataItem(
            pen=pg.mkPen(Q_WARM, style=QtCore.Qt.DotLine, width=1.6), symbol="o", symbolSize=3,
            symbolPen=None, symbolBrush=Q_WARM, connect="finite")
        self._plot.addItem(self._local_curve)
        self._dom_curve = pg.PlotDataItem(pen=pg.mkPen(Q_WARM, width=1.2), connect="finite")
        self._non_curve = pg.PlotDataItem(pen=pg.mkPen(Q_COLD, width=1.2), connect="finite")
        self._plot.addItem(self._dom_curve)
        self._plot.addItem(self._non_curve)
        # The kink bands.
        self._kink_bands: list = []
        self._legend_entries = [
            (self._canon_curve, lambda n=self._source: n),           # no self: no cycle
            (self._hull_curve, lambda: "D**(h): concave envelope of fitted τ(q)"),
            (self._local_curve, lambda: "Legendre of fitted τ(q), local cubic (xsmurf legendre2)"),
            (self._dom_curve, lambda: "dominant chains"),
            (self._non_curve, lambda: "non-dominant chains")]
        self._peak_text = pg.TextItem(color=current().ink, anchor=(0.5, 1.2))
        self._plot.addItem(self._peak_text)

        from dynamix.shell.window_fit import fit_to_screen, remember_geometry

        fit_to_screen(self, 950, 700)
        remember_geometry(self, "spectrum")

    @staticmethod
    def _drawn(item) -> bool:
        if isinstance(item, pg.ScatterPlotItem):
            return item.isVisible() and len(item.data) > 0
        x = getattr(item, "xData", None)
        return item.isVisible() and x is not None and len(x) > 0

    def _sync_legend(self) -> None:
        """The legend lists exactly the items that are drawn, under their current names, then
        every spectrum drawn from the D(h) comparison by its display name, its full name and its
        bars' kind the tooltip, then one "board bars: ±1σ" row while any of them draws bars (the
        construction's own histogram keeps its eq. 39 bars)."""
        if not hasattr(self, "_legend"):
            return
        entries = list(self._legend_entries)
        wanted = [(item, name_of()) for item, name_of in entries if self._drawn(item)]
        if wanted != self._in_legend.get("order"):
            self._legend.clear()
            for item, name in wanted:
                self._legend.addItem(item, name)
            self._in_legend = {"order": wanted}

    def _recompute(self) -> None:
        hd = self._current_hd()
        if hd is not None:
            lo, hi = float(self._lo_spin.value()), float(self._hi_spin.value())
            mode = self.fit_mode()
            self._fit = spectra.fit_spectra(
                hd, lo, hi, eta=self._eta_spin.value(), frame=self._frame_combo.currentText(),
                fit_mode=mode, log2_L=self._log2_L if mode != "naive" else None)
            f = self._fit.get("focus")
            if f is None:
                self._focus_readout.setText("")
            elif f.get("branch") == "unavailable":
                self._focus_readout.setText(f"focus: unavailable ({f.get('reason', '')})")
            else:
                hn = np.asarray(f["h_q_mean_naive"]); hf = np.asarray(f["h_q_mean"])
                dhn = float(hn.max() - hn.min()); dhf = float(hf.max() - hf.min())
                x0 = f["x0"]
                x0_s = "inf" if not np.isfinite(x0) else f"{x0:.2f}"
                self._focus_readout.setText(
                    f"{f['branch']} · x₀={x0_s} · Δh {dhn:.3f}→{dhf:.3f} · "
                    f"SSE {f['sse']:.3g} (naive {f['sse_naive']:.3g})")
            h = np.asarray(self._fit["h"])
            D = np.asarray(self._fit["D"])
            finite = np.isfinite(h) & np.isfinite(D)
            self._canon_curve.setData(h[finite], D[finite])
            q_own = np.asarray(self._fit["q_list"], dtype=np.float64)
            self._own_items["tau"].setData(q_own, np.asarray(self._fit["tau"], dtype=np.float64))
            self._own_items["h"].setData(q_own, np.asarray(self._fit["h"], dtype=np.float64))
            self._own_items["cq"].setData(q_own, spectra.specific_heat(q_own, self._fit["tau"]))
            h_err = np.asarray(self._fit["h_err"])[finite]
            D_err = np.asarray(self._fit["D_err"])[finite]
            self._canon_err.setData(
                x=h[finite], y=D[finite],
                width=np.where(np.isfinite(h_err), 2.0 * h_err, 0.0),
                height=np.where(np.isfinite(D_err), 2.0 * D_err, 0.0))
            if finite.any():
                i = int(np.nanargmax(np.where(finite, D, -np.inf)))
                self._peak_text.setPos(float(h[i]), float(D[i]))
                self._peak_text.setText(f"h*={h[i]:.3f}  D*={D[i]:.3f}")
            if self._hull_check.isChecked():
                hull = spectra.legendre_dh(self._fit["q_list"], self._fit["tau"])
                self._hull_curve.setData(hull["h"], hull["D"])
            else:
                self._hull_curve.setData([], [])
            if self._local_check.isChecked():
                local = spectra.legendre_local(self._fit["q_list"], self._fit["tau"])
                self._local_curve.setData(local["h"], local["D"])
            else:
                self._local_curve.setData([], [])
        self._update_tangent()
        self._update_kink_geometry()
        self._update_grouping()
        self._update_kinks()
        self._sync_legend()
        self.fitChanged.emit(self._fit)

    # -- beyond the hull: the Gaussian ensemble, the kinks ------------------------------------
    def _scale_window(self) -> tuple:
        return float(self._lo_spin.value()), float(self._hi_spin.value())

    def _update_kinks(self) -> None:
        """The kink check on τ(q) (spec 15): the h interval the Legendre spectrum bridges at
        each kink shaded on D(h); cleared when off or when τ is smooth."""
        for band in self._kink_bands:
            self._plot.removeItem(band)
        self._kink_bands = []
        if self.kink_check is None or not self.kink_check.isChecked() or self._fit is None:
            return
        from dynamix.core.nonconcave import kink_flags

        warm = pg.mkColor(*Q_WARM)
        fill = pg.mkColor(*Q_WARM)
        fill.setAlpha(40)
        for k in kink_flags(self._fit["q_list"], self._fit["tau"]):
            band = pg.LinearRegionItem(values=(k["h_lo"], k["h_hi"]), orientation="vertical",
                                       brush=pg.mkBrush(fill), pen=pg.mkPen(warm), movable=False)
            band.setToolTip(f"kink at q* = {k['q']:.2f}: h jumps {k['h_lo']:.2f} → {k['h_hi']:.2f}")
            self._plot.addItem(band)
            self._kink_bands.append(band)

    def _update_kink_geometry(self) -> None:
        """The two one-sided tangents at q_c on τ(q), the envelope's chord across (h_l, h_h) on
        D(h) when D** is drawn, and the reading."""
        fit = getattr(self, "_fit", None)
        wanted = fit is not None and self._geometry_check.isChecked()
        got = spectra.kink_interval(fit["q_list"], fit["tau"]) if wanted else None
        for item in (self._tangent_left, self._tangent_right, self._kink_label, self._chord):
            item.setVisible(got is not None)
        if got is None:
            return
        q = np.asarray(fit["q_list"], dtype=np.float64)
        span = np.array([np.nanmin(q), np.nanmax(q)])
        self._tangent_left.setData(span, got["tau_c"] + got["h_h"] * (span - got["q_c"]))
        self._tangent_right.setData(span, got["tau_c"] + got["h_l"] * (span - got["q_c"]))
        text = f"q_c = {got['q_c']:g}: h_h = {got['h_h']:.3f} (left slope), h_l = {got['h_l']:.3f} (right slope)"
        hull = spectra.legendre_dh(q, fit["tau"])
        if hull["h"].size >= 2 and self._hull_check.isChecked():
            ends = np.array([got["h_l"], got["h_h"]])
            self._chord.setData(ends, np.interp(ends, hull["h"], hull["D"]))
        else:
            self._chord.setVisible(False)
        self._kink_label.setText(text)
        self._kink_label.setPos(got["q_c"], got["tau_c"])

    def _phase_tangent(self) -> "dict | None":
        """The tangent at the phase transition off the current fit while the tangent is on."""
        fit = getattr(self, "_fit", None)
        if fit is None or not self.tangent_check.isChecked():
            return None
        return spectra.phase_transition_tangent(fit["q_list"], fit["tau"], fit["h"], fit["D"])

    def _tangent_now(self) -> "dict | None":
        """The tangent drawn on D(h) now, in the board's keys; None when none is drawn."""
        got = self._phase_tangent()
        if got is None:
            return None
        return {"q_c": got["q_c"], "h_c": got["h_c"], "D_c": got["D_c"], "slope": got["q_c"],
                "intercept": got["intercept"]}

    def _update_tangent(self) -> None:
        """The tangent at the phase transition off the current fit, drawn across the view;
        hidden while the tangent is off."""
        items = (self._tangent_line, self._tangent_marker, self._tangent_label)
        got = self._phase_tangent()
        for item in items:
            item.setVisible(got is not None)
        if got is None:
            return
        x = np.asarray(self._plot.getViewBox().viewRange()[0], dtype=np.float64)
        self._tangent_line.setData(x, got["intercept"] + got["q_c"] * x)
        self._tangent_marker.setData([0.0], [got["intercept"]])
        self._tangent_label.setHtml(_tangent_html(got['intercept'], got['q_c']))
        self._tangent_label.setToolTip("the tangent to D(h) at q_c, the convexity-loss order; its intercept at h = 0 is −τ(q_c)")
        self._tangent_label.setPos(0.0, got["intercept"])

    def _update_grouping(self) -> None:
        if self._chains is None or self._current_hd() is None or self._scales is None:
            return
        payload = chain_groups.grouping_payload(self._chains, self._scales.size)
        mode = chain_groups.MODES[self._gmode_combo.currentIndex()]
        dom = chain_groups.classify_chains(
            payload, scale_idx=int(self._gscale_spin.value()),
            q=float(self._gq_spin.value()), mode=mode,
            dom_percentile=float(self._gpct_spin.value()),
            log_thresh=float(self._gthresh_spin.value()),
            chainmax=self._gsup_check.isChecked(),
            min_len=int(self._gminlen_spin.value()))
        changed = self._grouping is None or not np.array_equal(dom, self._grouping)
        self._grouping = dom
        self._gcount_label.setText(f"{int(dom.sum())} dominant / {dom.size}")
        if changed:
            self.broadcast_grouping()
        if not self._gspectra_check.isChecked():
            self._dom_curve.setData([], [])
            self._non_curve.setData([], [])
            return
        hd = self._current_hd()
        q_list = np.asarray(hd["q_list"], dtype=np.float64)
        lo, hi = float(self._lo_spin.value()), float(self._hi_spin.value())
        sup = self._table_combo.currentText() == "sup (cmax)"
        for curve, mask in ((self._dom_curve, dom), (self._non_curve, ~dom)):
            if not mask.any():
                curve.setData([], [])
                continue
            tables = chain_groups.subset_hd(self._chains, self._scales, q_list, mask,
                                            min_chain_len=self._min_chain_len)
            table = tables[1] if sup else tables[0]
            fit = spectra.fit_spectra(table, lo, hi, eta=self._eta_spin.value(),
                                      frame=self._frame_combo.currentText())
            h = np.asarray(fit["h"])
            D = np.asarray(fit["D"])
            finite = np.isfinite(h) & np.isfinite(D)
            curve.setData(h[finite], D[finite])
