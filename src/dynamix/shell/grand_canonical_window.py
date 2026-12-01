# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The grand-canonical spectrum D(h, β) of Arnéodo, Bacry, Jaffard and Muzy 1997 as a fitting tool
of its own (spec 30 §3.11): over a sample set that carries the scale each leader's supremum sits
at (the CWT leaders), the two-parameter partition function Z(q, μ, a) = Σ ℓ^q a*^μ, τ(q, μ) over
the scale window, D(h, β) = min_{q, μ}(q h + μ(1 + β) − τ(q, μ)) drawn as a map over (h, β) with
its contours, the projection max_β D(h, β) (the ordinary spectrum) and the slice at a chosen β,
which is what Pin sends to Spectra: one slice with its own τ_β(q), h(q) and D(q) curves. A
second tab draws the surface in 3-D through pyvista when it is installed.
"""
from __future__ import annotations

import threading

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from dynamix.core import grand_canonical as gc
from dynamix.core.partition_tables import moment_grid
from dynamix.shell.theme import current
from dynamix.shell.multifractal_window import WheelAxisViewBox, add_zero_lines, tip_sample_sets
from dynamix.shell.shared_range import SharedRangeFollower
from dynamix.shell.window_fit import TOOL_WINDOW, show_while_inactive

#: What the Samples combo says when no set carries the supremum's scale.
NO_SET = "No sample set carries the scale of the supremum: run the CWT leaders"


class _Signals(QtCore.QObject):
    done = QtCore.Signal(int, object)


class _Job(QtCore.QRunnable):
    def __init__(self, generation, entry, settings):
        super().__init__()
        self.generation, self.entry, self.settings = generation, entry, settings
        self.signals = _Signals()
        self.cancel = threading.Event()

    def run(self):
        try:
            e, s = self.entry, self.settings
            weights = e.get("weights")
            Z = gc.log2_partition(e["mods"], e["sup_scale"], e["scales"], s["q"], s["mu"], weights)
            t = gc.tau_table(Z, e["scales"], s["lo"], s["hi"])
            L = gc.legendre_2d(t["tau"], s["q"], s["mu"], s["h"], s["beta"])
            result = {"ensemble": {"q": s["q"], "mu": s["mu"], "scales": np.asarray(e["scales"], float),
                                   "log2_Z": Z, "tau": t["tau"], "r2": t["r2"], "used": t["used"]},
                      "legendre": L, "projection": gc.projection(L["D"]), "settings": s}
        except Exception as exc:
            result = {"error": str(exc)}
        self.signals.done.emit(self.generation, result)


class GrandCanonicalWindow(SharedRangeFollower, QtWidgets.QDialog):
    fitChanged = QtCore.Signal(object)

    def __init__(self, sets, *, log2_L=None, levels=None, source="", parent=None, physical_of_log2a=None):
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        self.setModal(False)
        self.setWindowTitle(f"Grand-canonical spectrum — {source}")
        self._sets = {k: v for k, v in sets.items() if v.get("sup_scale") is not None}
        self._source = source
        self._fit, self._generation, self._jobs = None, 0, {}
        self._last_name = None
        self._last_result = None
        self._surface = None
        layout = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.source_combo = QtWidgets.QComboBox()
        self.source_combo.addItems(list(self._sets) or [NO_SET])
        self.source_combo.setEnabled(bool(self._sets))
        if self._sets:
            tip_sample_sets(self.source_combo)
        row.addWidget(QtWidgets.QLabel("Samples"))
        row.addWidget(self.source_combo)
        self.apply_button = QtWidgets.QPushButton("Compute D(h, β)")
        self.apply_button.setEnabled(bool(self._sets))
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        row.addWidget(self.apply_button)
        row.addWidget(self.cancel_button)
        row.addWidget(self._make_follow_check())
        layout.addLayout(row)
        self.spins = {}
        scales = np.asarray(next(iter(self._sets.values()))["scales"], float) if self._sets else np.array([2.0, 64.0])
        lo, hi = (levels if levels and None not in levels else (np.log2(scales).min(), np.log2(scales).max()))
        grid = QtWidgets.QGridLayout()
        specs = [("q min", -4., -200., 200., .5), ("q max", 4., -200., 200., .5), ("Δq", .5, .01, 10., .1),
                 ("μ min", -4., -256., 256., .5), ("μ max", 4., -256., 256., .5), ("Δμ", .5, .01, 64., .25),
                 ("h min", -1., -100., 100., .1), ("h max", 2., -100., 100., .1), ("Δh", .025, .001, 1., .01),
                 ("β min", -1., -100., 100., .1), ("β max", 3., -100., 100., .1), ("Δβ", .1, .001, 10., .05),
                 ("log₂a min", lo, -20., 30., .5), ("log₂a max", hi, -20., 30., .5)]
        for k, (label, value, minimum, maximum, step) in enumerate(specs):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setDecimals(3)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            spin.setValue(value)
            spin.setKeyboardTracking(False)
            self.spins[label] = spin
            r, c = divmod(k, 3)
            grid.addWidget(QtWidgets.QLabel(label), r, 2 * c)
            grid.addWidget(spin, r, 2 * c + 1)
        layout.addLayout(grid)
        self.note = QtWidgets.QLabel("Z(q, μ, a) = Σ ℓ^q a*^μ over the cells, a* the scale each leader's supremum sits at; "
                                     "D(h, β) = min over (q, μ) of q h + μ(1 + β) − τ(q, μ) (Arnéodo, Bacry, Jaffard and "
                                     "Muzy 1997). A cusp sits at β = 0, a chirp at its oscillation exponent; a minimum on "
                                     "the q or μ limit is an upper bound. Pin sends one slice at the chosen β.")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        pick = QtWidgets.QHBoxLayout()
        pick.addWidget(QtWidgets.QLabel("slice at β"))
        self.beta_spin = QtWidgets.QDoubleSpinBox()
        self.beta_spin.setDecimals(3)
        self.beta_spin.setRange(-100.0, 100.0)
        self.beta_spin.setSingleStep(0.1)
        self.beta_spin.setValue(0.0)
        self.beta_spin.setKeyboardTracking(False)
        self.beta_spin.setToolTip("The β the D(h) panel, the τ panel and a pinned row read the spectrum at; the row "
                                  "carries that slice's own τ_β(q), h(q) and D(q)")
        pick.addWidget(self.beta_spin)
        pick.addStretch(1)
        from dynamix.shell.spectra_board import ReplaceButton

        self.send_buttons, self.replace_buttons = {}, {}
        for curve, text in (("slice", "Pin slice on Spectra"), ("projection", "Pin projection on Spectra")):
            button = QtWidgets.QPushButton(text)
            button.setToolTip("Pin this spectrum on Spectra")
            button.clicked.connect(lambda _c=False, curve=curve: self.send_to_board(curve))
            replace = ReplaceButton(self, "grand_canonical",
                                    lambda replace, curve=curve: self.send_to_board(curve, replace=replace),
                                    f"{curve} spectrum", button, curve=curve,
                                    table=lambda w: ((w._fit or {}).get("settings") or {}).get("set"))
            self.send_buttons[curve], self.replace_buttons[curve] = button, replace
            pick.addWidget(button)
            pick.addWidget(replace)
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.setToolTip("The map's panels as a PNG, with a record naming the grids, the peak and the slice")
        self.export_button.clicked.connect(lambda _c=False: self._export_figure())
        pick.addWidget(self.export_button)
        layout.addLayout(pick)
        self.tabs = QtWidgets.QTabWidget()
        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setBackground(current().ground)
        ink = current().ink
        self.map_plot = self._glw.addPlot(row=0, col=0, viewBox=WheelAxisViewBox())
        self.map_plot.setLabel("bottom", "h")
        self.map_plot.setLabel("left", "β")
        self.map_plot.setTitle("D(h, β)")
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(pg.colormap.get("viridis"))
        self.map_plot.addItem(self.image)
        self.contours = []
        self.colorbar = pg.ColorBarItem(values=(-1.0, 2.0), colorMap=pg.colormap.get("viridis"), interactive=False)
        self.colorbar.setImageItem(self.image, insert_in=self.map_plot)
        self.peak = pg.ScatterPlotItem(size=9, pen=pg.mkPen(ink), brush=pg.mkBrush(None), symbol="o")
        self.map_plot.addItem(self.peak)
        self.slice_line = pg.InfiniteLine(angle=0, pen=pg.mkPen(ink, style=QtCore.Qt.PenStyle.DashLine))
        self.map_plot.addItem(self.slice_line)
        self.dh_plot = self._glw.addPlot(row=0, col=1, viewBox=WheelAxisViewBox())
        self.dh_plot.setLabel("bottom", "h")
        self.dh_plot.setLabel("left", "D")
        self.dh_plot.addLegend(offset=(-8, 8))
        add_zero_lines(self.dh_plot)
        self.projection_curve = self.dh_plot.plot(pen=pg.mkPen(ink, width=1.2, style=QtCore.Qt.PenStyle.DotLine),
                                                  connect="finite", name="projection max_β D(h, β)")
        self.slice_curve = self.dh_plot.plot(pen=pg.mkPen(ink, width=2), connect="finite", name="slice at β")
        self.edge_points = pg.ScatterPlotItem(size=6, pen=pg.mkPen(ink), brush=pg.mkBrush(None), symbol="o")
        self.dh_plot.addItem(self.edge_points)
        self.tau_plot = self._glw.addPlot(row=1, col=1, viewBox=WheelAxisViewBox())
        self.tau_plot.setLabel("bottom", "q")
        self.tau_plot.setLabel("left", "τ_β(q)")
        add_zero_lines(self.tau_plot)
        self.tau_curve = self.tau_plot.plot(pen=pg.mkPen(ink, width=1.5), connect="finite", symbol="o", symbolSize=4)
        self.mu_plot = self._glw.addPlot(row=1, col=0, viewBox=WheelAxisViewBox())
        self.mu_plot.setLabel("bottom", "μ")
        self.mu_plot.setLabel("left", "τ(q, μ)")
        self.mu_plot.setTitle("τ against μ, one line per q")
        self.mu_curves = []
        self.tabs.addTab(self._glw, "map")
        self.surface_host = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self.surface_host)
        self.tabs.addTab(self.surface_host, "surface (3-D)")
        self.tabs.currentChanged.connect(lambda i: self._draw_surface() if i == 1 else None)
        layout.addWidget(self.tabs, 1)
        self.readout = QtWidgets.QLabel("Compute D(h, β) to begin." if self._sets else NO_SET)
        self.readout.setWordWrap(True)
        layout.addWidget(self.readout)
        self.apply_button.clicked.connect(self._compute)
        self.cancel_button.clicked.connect(self._cancel)
        for spin in self.spins.values():
            spin.valueChanged.connect(lambda _v: self._retract())
        for label in ("log₂a min", "log₂a max"):
            self.spins[label].valueChanged.connect(lambda _v: self._publish_range(
                self.spins["log₂a min"].value(), self.spins["log₂a max"].value()))
        self.source_combo.currentTextChanged.connect(lambda _t: self._retract())
        self.beta_spin.valueChanged.connect(lambda _v: self._draw_slice())
        self.resize(1180, 760)
        from dynamix.shell.window_fit import fit_to_screen, remember_geometry
        fit_to_screen(self, 1180, 760)
        remember_geometry(self, "grand_canonical")

    # ------------------------------------------------------------------------------- the range

    def _apply_scale_window(self, log2_a_min: float, log2_a_max: float) -> None:
        for label, v in (("log₂a min", log2_a_min), ("log₂a max", log2_a_max)):
            spin = self.spins[label]
            if spin.value() != v:
                spin.blockSignals(True)
                spin.setValue(float(v))
                spin.blockSignals(False)
        self._retract()

    # ------------------------------------------------------------------------------- compute

    def current_fit(self):
        return self._fit

    def _retract(self):
        self._fit = None
        if self._last_name:
            self.fitChanged.emit({"name": self._last_name, "valid": False})
        self.image.clear()
        for item in self.contours:                     # children of the image, not items of the plot
            item.setParentItem(None)
            if item.scene() is not None:
                item.scene().removeItem(item)
        self.contours = []
        for item in (self.projection_curve, self.slice_curve, self.tau_curve):
            item.setData([], [])
        self.edge_points.setData([], [])
        self.peak.setData([], [])
        for item in self.mu_curves:
            self.mu_plot.removeItem(item)
        self.mu_curves = []

    def _cancel(self):
        for job in self._jobs.values():
            job.cancel.set()
        self._jobs.clear()
        self._generation += 1
        self.cancel_button.setEnabled(False)

    def _compute(self):
        if not self._sets:
            self.readout.setText(NO_SET)
            return
        self._cancel()
        self._retract()
        v = {k: s.value() for k, s in self.spins.items()}
        try:
            q = moment_grid(v["q min"], v["q max"], v["Δq"], max_points=401)
            mu = moment_grid(v["μ min"], v["μ max"], v["Δμ"], max_points=257)
            h = moment_grid(v["h min"], v["h max"], v["Δh"], max_points=2001)
            beta = moment_grid(v["β min"], v["β max"], v["Δβ"], max_points=401)
            if q.size * mu.size > 65536:
                raise ValueError("q/μ grid exceeds 65536 pairs; widen increments")
            if v["log₂a max"] <= v["log₂a min"]:
                raise ValueError("scale maximum must exceed minimum")
        except ValueError as exc:
            self.readout.setText(str(exc))
            return
        settings = {"q": q, "mu": mu, "h": h, "beta": beta, "lo": v["log₂a min"], "hi": v["log₂a max"],
                    "set": self.source_combo.currentText()}
        self._last_name = f"{self._source} · {self.source_combo.currentText()}, grand-canonical spectrum"
        job = _Job(self._generation, self._sets[self.source_combo.currentText()], settings)
        job.signals.done.connect(self._completed)
        self._jobs[self._generation] = job
        self.cancel_button.setEnabled(True)
        self.readout.setText("Computing the two-parameter partition function…")
        QtCore.QThreadPool.globalInstance().start(job)

    @QtCore.Slot(int, object)
    def _completed(self, generation, result):
        self._jobs.pop(generation, None)
        if generation != self._generation:
            return
        self.cancel_button.setEnabled(False)
        if "error" in result:
            self.readout.setText(result["error"])
            return
        e, L, s = result["ensemble"], result["legendre"], result["settings"]
        if int(np.sum(e["used"])) < 2:
            self.readout.setText("At least two scales inside the window are needed for τ(q, μ).")
            return
        self._last_result = result
        D = np.asarray(L["D"], float)
        finite = np.isfinite(D)
        self._fit = {"name": self._last_name, "kind": "grand-canonical spectrum", "valid": bool(finite.any()),
                     "window": (s["lo"], s["hi"]), "h": L["h"], "beta": L["beta"], "D_hb": D, "edge": L["edge"],
                     "projection": result["projection"], "q": e["q"], "mu": e["mu"], "tau": e["tau"],
                     "settings": s, "ensemble": e}
        self._draw_map()
        self._draw_mu_lines()
        self._draw_slice(emit=False)
        n_edge = int(np.sum(L["edge"]))
        r2 = e["r2"][np.isfinite(e["r2"])]
        peak = self._peak()
        self.readout.setText(
            f"{int(np.sum(e['used']))} of {np.size(e['scales'])} scales · "
            + (f"min partition R² {r2.min():.3f} · " if r2.size else "no finite τ(q, μ) · ")
            + f"q {e['q'].min():g}–{e['q'].max():g} ({e['q'].size}), μ {e['mu'].min():g}–{e['mu'].max():g} ({e['mu'].size})\n"
            + (f"D(h, β) peaks at h = {peak[0]:.3g}, β = {peak[1]:.3g} (D = {peak[2]:.3g})" if peak else "no finite value")
            + f" · {n_edge} of {int(finite.sum())} minima on the q or μ limit (upper bounds, open circles on the slice)."
            + " Negative values retained; the projection over β is the ordinary D(h).")
        self.fitChanged.emit(self._fit)

    def _peak(self):
        f = self._fit
        if f is None or not np.isfinite(f["D_hb"]).any():
            return None
        k, b = np.unravel_index(np.nanargmax(f["D_hb"]), f["D_hb"].shape)
        return float(f["h"][k]), float(f["beta"][b]), float(f["D_hb"][k, b])

    # ------------------------------------------------------------------------------- drawing

    def _draw_map(self):
        f = self._fit
        h, beta, D = f["h"], f["beta"], f["D_hb"]
        img = np.where(np.isfinite(D), D, np.nan).T              # rows β, columns h
        self.image.setImage(img, autoLevels=False)
        lo, hi = (np.nanmin(D), np.nanmax(D)) if np.isfinite(D).any() else (-1.0, 2.0)
        self.image.setLevels((lo, hi))
        self.colorbar.setLevels((lo, hi))
        dh = float(h[1] - h[0]) if h.size > 1 else 1.0
        db = float(beta[1] - beta[0]) if beta.size > 1 else 1.0
        self.image.setRect(QtCore.QRectF(float(h[0]) - dh / 2, float(beta[0]) - db / 2, dh * h.size, db * beta.size))
        for item in self.contours:                     # children of the image, not items of the plot
            item.setParentItem(None)
            if item.scene() is not None:
                item.scene().removeItem(item)
        self.contours = []
        ink = current().ink
        for level in (0.0, 0.5, 1.0, 1.5, 2.0):
            if lo < level < hi:
                iso = pg.IsocurveItem(data=np.nan_to_num(img, nan=lo - 1.0), level=level,
                                      pen=pg.mkPen(ink, width=0.8), axisOrder="row-major")
                iso.setParentItem(self.image)
                self.contours.append(iso)
        peak = self._peak()
        self.peak.setData([peak[0]], [peak[1]]) if peak else self.peak.setData([], [])
        self.map_plot.setXRange(float(h[0]), float(h[-1]), padding=0.0)
        self.map_plot.setYRange(float(beta[0]), float(beta[-1]), padding=0.0)
        self.projection_curve.setData(h, f["projection"])
        self.dh_plot.setXRange(float(h[0]), float(h[-1]), padding=0.0)
        # the spectrum's own window, widened to the data: a set without cell weights peaks below 0
        finite = f["projection"][np.isfinite(f["projection"])]
        y_lo = min(-0.5, float(finite.min()) - 0.1) if finite.size else -0.5
        y_hi = max(2.5, float(finite.max()) + 0.1) if finite.size else 2.5
        self.dh_plot.setYRange(y_lo, y_hi, padding=0.0)
        if self.tabs.currentIndex() == 1:
            self._draw_surface()

    def _draw_mu_lines(self):
        f = self._fit
        for item in self.mu_curves:
            self.mu_plot.removeItem(item)
        self.mu_curves = []
        q, mu, tau = f["q"], f["mu"], f["tau"]
        step = max(1, q.size // 9)
        for k in range(0, q.size, step):
            pen = pg.mkPen(pg.intColor(k, hues=max(q.size, 1)), width=1)
            item = self.mu_plot.plot(mu, tau[k], pen=pen, connect="finite", name=f"q = {q[k]:g}")
            self.mu_curves.append(item)

    def _slice_beta(self) -> float:
        return float(self.beta_spin.value())

    def _draw_slice(self, emit: bool = True):
        f = self._fit
        if f is None:
            return
        beta = self._slice_beta()
        self.slice_line.setPos(beta)
        D = gc.slice_spectrum(f["tau"], f["q"], f["mu"], beta, f["h"])
        c = gc.slice_curves(f["tau"], f["q"], f["mu"], beta)
        b = int(np.argmin(np.abs(f["beta"] - beta)))
        edge = np.asarray(f["edge"], bool)[:, b] if np.isfinite(f["D_hb"][:, b]).any() else np.zeros(f["h"].size, bool)
        self.slice_curve.setData(f["h"], np.where(edge, np.nan, D))
        self.edge_points.setData(f["h"][edge], D[edge])
        if np.isfinite(c["tau"]).any():                # its symbols are a scatter, which needs a finite point
            self.tau_curve.setData(c["q"], c["tau"])
        else:
            self.tau_curve.setData([], [])
        self.slice_curve.opts["name"] = f"slice at β = {beta:g}"
        if emit:
            self.fitChanged.emit(self._fit)

    def _draw_surface(self):
        """The D(h, β) surface in 3-D through pyvista's Qt interactor, built on the first look;
        a label says so when pyvista is not installed."""
        f = self._fit
        host_layout = self.surface_host.layout()
        if self._surface is None:
            try:
                from pyvistaqt import QtInteractor
            except Exception as exc:                       # pragma: no cover - depends on the install
                note = QtWidgets.QLabel(f"The 3-D surface needs pyvista and pyvistaqt ({exc}).")
                note.setWordWrap(True)
                host_layout.addWidget(note)
                self._surface = False
                return
            self._surface = QtInteractor(self.surface_host)
            host_layout.addWidget(self._surface.interactor)
        if self._surface is False or f is None:
            return
        import pyvista as pv

        h, beta, D = f["h"], f["beta"], np.asarray(f["D_hb"], float)
        H, B = np.meshgrid(h, beta, indexing="ij")
        Z = np.where(np.isfinite(D), D, np.nan)
        grid = pv.StructuredGrid(H, B, np.nan_to_num(Z, nan=np.nanmin(Z) if np.isfinite(Z).any() else 0.0))
        grid["D"] = Z.ravel(order="F")
        self._surface.clear()
        self._surface.add_mesh(grid, scalars="D", cmap="viridis", nan_opacity=0.0, show_scalar_bar=True)
        self._surface.show_grid(xtitle="h", ytitle="β", ztitle="D")
        self._surface.reset_camera()

    # ------------------------------------------------------------------------------- the producer protocol

    def spectrum(self, curve: str = "slice"):
        """The producer protocol (spec 48): the slice at the chosen β with its own τ_β(q), h(q), D(q)
        and c(q) curves, or the projection max_β D(h, β) with the μ = 0 column's curves (the
        canonical τ(q)); None before a Compute."""
        from dynamix.core.spectra import specific_heat
        from dynamix.shell.spectra_board import from_fit

        f = self._fit
        if f is None:
            return None
        s = f["settings"]
        grids = {"q": {"min": float(f["q"].min()), "max": float(f["q"].max()), "n": int(f["q"].size)},
                 "mu": {"min": float(f["mu"].min()), "max": float(f["mu"].max()), "n": int(f["mu"].size)}}
        if curve == "projection":
            name = f"{f['name']}, projection"
            D = np.asarray(f["projection"], float)
            c = gc.slice_curves(f["tau"], f["q"], f["mu"][np.abs(f["mu"]) == np.abs(f["mu"]).min()][:1],
                                0.0) if np.isfinite(f["tau"]).any() else None
            k0 = int(np.argmin(np.abs(f["mu"])))
            tau0 = np.asarray(f["tau"], float)[:, k0]
            c = {"q": f["q"], "tau": tau0, "h": np.gradient(tau0, f["q"]) if f["q"].size > 1 else np.full(f["q"].size, np.nan)}
            c["D"] = f["q"] * c["h"] - c["tau"]
            settings = {"curve": "projection", **grids, "beta": None}
            point_class = None
        else:
            beta = self._slice_beta()
            name = f"{f['name']}, slice β = {beta:g}"
            D = gc.slice_spectrum(f["tau"], f["q"], f["mu"], beta, f["h"])
            c = gc.slice_curves(f["tau"], f["q"], f["mu"], beta)
            settings = {"curve": "slice", **grids, "beta": float(beta)}
            b = int(np.argmin(np.abs(f["beta"] - beta)))
            edge = np.asarray(f["edge"], bool)[:, b]
            point_class = np.where(edge, "upper_bound", "estimate").astype("<U12")
        entry = from_fit(self, {"name": name, "h": f["h"], "D": D}, "grand_canonical", scale_window=f["window"],
                         table=s["set"], settings=settings)
        curves = {"tau": (c["q"], c["tau"]), "h": (c["q"], c["h"]), "D": (c["q"], c["D"])}
        cq = specific_heat(c["q"], c["tau"])
        if np.isfinite(cq).any():
            curves["c"] = (c["q"], cq)
        entry.curves = {k: entry._curve(k, v) for k, v in curves.items()}
        entry.q, entry.tau = entry.curves["tau"]["q"], entry.curves["tau"]["values"]
        if point_class is not None:
            entry.point_class = point_class
        return entry

    def send_to_board(self, curve: str = "slice", replace: bool = False) -> bool:
        from dynamix.shell.spectra_board import send

        return send(self, self.spectrum(curve), "nothing to pin: Compute D(h, β) first", replace=replace)

    # ------------------------------------------------------------------------------- the exported figure

    def _export_figure(self) -> None:
        from dynamix.shell.spectra_board import ancestor_with

        main = ancestor_with(self.parentWidget(), "_export_comparison_figure")
        if main is not None:
            main._export_comparison_figure(self, "grand_canonical")

    def figure_record(self) -> dict:
        """What an exported figure of the map's panels records: the panels' axes, the set, the
        controls and the β of the slice; after a Compute, the scale window in log₂ a, the q, μ, h and
        β grids it ran on, the peak of D(h, β) (h, β, D) and the count of minima on a q or μ limit,
        the projection max_β D(h, β) and the slice over h with the slice's points on a limit, and the
        slice's τ_β(q)."""
        from dynamix.model.spectra_board import plain

        f, beta = self._fit, self._slice_beta()
        out = {"window": "grand_canonical", "source": self._source,
               "panels": [{"x": p.getAxis("bottom").labelText, "y": p.getAxis("left").labelText}
                          for p in (self.map_plot, self.dh_plot, self.mu_plot, self.tau_plot)],
               "set": self.source_combo.currentText(),
               "controls": {label: spin.value() for label, spin in self.spins.items()}, "slice_beta": beta}
        if f is not None:
            b = int(np.argmin(np.abs(f["beta"] - beta)))
            c = gc.slice_curves(f["tau"], f["q"], f["mu"], beta)
            out.update(scale_window=f["window"], peak=self._peak(), on_limits=int(np.sum(f["edge"])),
                       grids={k: {"min": float(np.min(f[k])), "max": float(np.max(f[k])), "n": int(np.size(f[k]))}
                              for k in ("q", "mu", "h", "beta")},
                       h=f["h"], projection=f["projection"],
                       slice=gc.slice_spectrum(f["tau"], f["q"], f["mu"], beta, f["h"]),
                       slice_on_limits=np.asarray(f["edge"], bool)[:, b], tau_slice={"q": c["q"], "tau": c["tau"]})
        return plain(out)

    # ------------------------------------------------------------------------------- the tool state

    def tool_state(self) -> dict:
        return {"spins": {label: float(spin.value()) for label, spin in self.spins.items()},
                "source": self.source_combo.currentText(), "beta": float(self.beta_spin.value()),
                "follow": bool(self.follow_check.isChecked()) if self.follow_check is not None else None,
                "last_name": self._last_name, "result": self._last_result}

    def restore_tool_state(self, state: dict, stale: bool = False) -> None:
        widgets = [*self.spins.values(), self.source_combo, self.beta_spin]
        for w in widgets:
            w.blockSignals(True)
        try:
            for label, value in (state.get("spins") or {}).items():
                if label in self.spins:
                    self.spins[label].setValue(float(value))
            source = state.get("source")
            if source is not None and self.source_combo.findText(source) >= 0:
                self.source_combo.setCurrentText(source)
            if state.get("beta") is not None:
                self.beta_spin.setValue(float(state["beta"]))
        finally:
            for w in widgets:
                w.blockSignals(False)
        if state.get("follow") is not None and self.follow_check is not None:
            self.follow_check.setChecked(bool(state["follow"]))
        result = state.get("result")
        if result is None:
            return
        self._last_name = state.get("last_name") or self._last_name
        self._completed(self._generation, result)
        if stale:
            self.readout.setText("The result changed since this spectrum was computed: Compute to refresh.\n"
                                 + self.readout.text())

    def closeEvent(self, event):
        self._cancel()
        super().closeEvent(event)
