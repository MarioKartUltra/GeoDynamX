# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The N-point statistics window: the two-phase medium's S₂ and autocovariance in the periodic and
the aperiodic estimator, the direction cuts, the chord-length densities with the lineal path, the
two-point cluster function against S₂, and S₃ on the chosen triangle shapes (Torquato, Random
Heterogeneous Materials, 2002, ch. 2). Reads the active ``npoint_statistics`` result; nothing
recomputes here. Lifecycle is main_window's: one window at a time, refreshed from the active result.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from dynamix.shell.plot_zoom import WheelAxisViewBox
from dynamix.shell.multifractal_window import Q_COLD, Q_WARM
from dynamix.shell.theme import current
from dynamix.shell.window_fit import TOOL_WINDOW, fit_to_screen, remember_geometry, show_while_inactive

__all__ = ["NPointWindow"]

_STYLES = {"aperiodic": QtCore.Qt.PenStyle.SolidLine, "periodic": QtCore.Qt.PenStyle.DashLine}


class NPointWindow(QtWidgets.QWidget):
    """Four panels over one result; :meth:`set_result` redraws from a new one."""

    exportRequested = QtCore.Signal()

    def __init__(self, result: dict, parent=None, physical=None):
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        self.setWindowTitle("N-point statistics")
        theme = current()
        # ``physical(length_px) -> (value, unit)`` is the owner's conversion of a pixel length; the
        # statistics stay in pixels and only the drawing converts.
        self._physical = physical
        self._per_px, self._unit = 1.0, "px"
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        bar = QtWidgets.QHBoxLayout()
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        bar.addWidget(self.note, 1)
        self.physical_check = QtWidgets.QCheckBox("Physical lengths")
        self.physical_check.setToolTip("Lags and chord lengths in the field's unit; unchecked, in pixels")
        self.physical_check.setEnabled(physical is not None)
        self.physical_check.setChecked(physical is not None)
        self.physical_check.toggled.connect(lambda _on: self.set_result(self._result))
        bar.addWidget(self.physical_check)
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.clicked.connect(lambda _c=False: self.exportRequested.emit())
        bar.addWidget(self.export_button)
        outer.addLayout(bar)
        self._figure = pg.GraphicsLayoutWidget()
        self._figure.setBackground(theme.ground)
        outer.addWidget(self._figure, 1)
        self.plots = {
            "S2": self._figure.addPlot(row=0, col=0, title="S₂(r) and χ(r)/χ(0)", viewBox=WheelAxisViewBox()),
            "cuts": self._figure.addPlot(row=0, col=1, title="S₂ along directions", viewBox=WheelAxisViewBox()),
            "chords": self._figure.addPlot(row=1, col=0, title="chord-length density and lineal path", viewBox=WheelAxisViewBox()),
            "C2": self._figure.addPlot(row=1, col=1, title="C₂ against S₂ and S₃ on shapes", viewBox=WheelAxisViewBox()),
            "enc2": self._figure.addPlot(row=0, col=2, title="encore 2PCF ξ₀(r)", viewBox=WheelAxisViewBox()),
            "encN": self._figure.addPlot(row=1, col=2, title="encore NPCF multipoles", viewBox=WheelAxisViewBox()),
        }
        for name, plot in self.plots.items():
            plot.setLogMode(x=(name not in ("encN",)), y=(name == "chords"))
            plot.setLabel("bottom", {"chords": "ℓ (px)", "encN": "bin combination"}.get(name, "r (px)"))
            plot.addLegend(offset=(-5, 5))
        self._result: dict = {}
        self.set_result(result)
        fit_to_screen(self, 1400, 720)
        remember_geometry(self, "npoint_window")

    @property
    def _glw(self) -> QtWidgets.QWidget:
        """The widget Export figure… renders."""
        return self._figure

    def figure_record(self) -> dict:
        """What an exported figure records: the estimators drawn, the phase, the lags, the Monte
        Carlo draws and seed, the chord quantum, and the curves the panels hold."""
        res = self._result
        rec = res.get("record") or {}
        return {"window": "npoint_statistics", "panels": list(self.plots), "input": res.get("input", "labels"),
                "estimators": list((res.get("S2") or {}).keys()), "phase": res.get("phase"),
                "r_max": rec.get("r_max"), "pairs": rec.get("pairs"), "seed": rec.get("seed"),
                "quantum": res.get("quantum"), "three_point": list((res.get("S3") or {}).keys()),
                "length_unit": self._unit, "unit_per_px": self._per_px,
                "encore": ((res.get("record") or {}).get("encore") if res.get("encore") else None),
                "curves": [f"npoint_statistics/{name}" for name in ("S2", "chi", "chords", "lineal", "C2", "S3")
                           if name in res or name in ("S2", "chi")]}

    def set_result(self, result: dict) -> None:
        self._result = result or {}
        for plot in self.plots.values():
            plot.clear()
            plot.legend.clear()
        if not self._result.get("S2"):
            self.note.setText("no n-point statistics on the active result")
            return
        self._draw()

    # -- the panels ----------------------------------------------------------------------------

    def _length_scale(self, r_ref: float) -> tuple[float, str]:
        """``(unit per pixel, unit)`` for the length axes: the conversion read once, at the
        largest lag, so one unit serves every panel; pixels without a conversion or with the
        switch off."""
        if self._physical is None or not self.physical_check.isChecked() or not r_ref > 0:
            return 1.0, "px"
        got = self._physical(float(r_ref))
        if got is None or got[1] == "px":
            return 1.0, "px"
        return float(got[0]) / float(r_ref), str(got[1])

    def _draw_encore(self, res: dict, cold, warm, ink) -> None:
        """The encore multipoles: ξ₀(r) per estimator at the bin centres, and the N-point
        coefficients per ℓ over the bin combinations, one line per order and ℓ."""
        enc = res.get("encore")
        p2, pn = self.plots["enc2"], self.plots["encN"]
        if not enc or not enc.get("available"):
            p2.setTitle("encore 2PCF ξ₀(r): off" if not enc else "encore: unavailable")
            return
        p2.setTitle("encore 2PCF ξ₀(r)")
        p2.addLine(y=0.0, pen=pg.mkPen(current().ink_muted, style=QtCore.Qt.PenStyle.DotLine))
        for est, entry in enc["estimators"].items():
            xi = entry.get("xi0")
            r = entry.get("r")
            if xi is not None and r is not None:
                p2.plot(self._per_px * np.asarray(r, float), np.asarray(xi, float), pen=self._pen(cold, est, 1.2), symbol="o",
                        symbolSize=5, symbolBrush=cold, symbolPen=None, name=f"ξ₀ {est}")
            for order, d in sorted(entry["orders"].items()):
                if order < 3 or d["values"].size == 0:
                    continue
                x = np.arange(d["values"].shape[1], dtype=float)
                for row in range(min(d["values"].shape[0], 4)):
                    ell = ",".join(str(int(v)) for v in d["ell"][row])
                    colour = pg.mkColor(warm if order == 3 else ink)
                    colour.setAlpha(255 - 50 * row)
                    pn.plot(x, d["values"][row], pen=pg.mkPen(colour, width=1.0, style=_STYLES.get(est)),
                            name=f"{order}PCF ℓ=({ell}) {est}")
        pn.setLabel("left", "raw DD coefficient")

    def _pen(self, colour, estimator: str = "aperiodic", width: float = 1.4):
        return pg.mkPen(colour, width=width, style=_STYLES.get(estimator, QtCore.Qt.PenStyle.SolidLine))

    def _draw(self) -> None:
        theme = current()
        res = self._result
        # A field read by its own values: the two-point function is the correlation ρ, the
        # three-point the third moment C₃, and the statistics of a set are not there.
        values = res.get("input") == "values"
        two, three = ("ρ", "C₃") if values else ("S₂", "S₃")
        for name, title in (("S2", "correlation ρ(r)" if values else "S₂(r) and χ(r)/χ(0)"),
                            ("cuts", f"{two} along directions"),
                            ("chords", "chords and lineal path: off under values" if values
                             else "chord-length density and lineal path"),
                            ("C2", "ρ and C₃ on shapes" if values else "C₂ against S₂ and S₃ on shapes")):
            self.plots[name].setTitle(title)
        phi = res.get("phi") or {}
        phase = int(res.get("phase", 1))
        p_phase = float(phi.get(phase, phi.get(str(phase), np.nan)))
        cold, warm, ink = pg.mkColor(*Q_COLD), pg.mkColor(*Q_WARM), pg.mkColor(theme.ink)
        from dynamix.core.wavelet_profiles import format_length

        first = res["S2"].get("aperiodic") or next(iter(res["S2"].values()))
        k, unit = self._per_px, self._unit = self._length_scale(float(np.max(np.asarray(first["r"], float))))
        for name, plot in self.plots.items():
            if name != "encN":
                plot.setLabel("bottom", f"{'ℓ' if name == 'chords' else 'r'} ({unit})")
        s2 = self.plots["S2"]
        for estimator, stats in res["S2"].items():
            r = np.asarray(stats.get("r_ring", stats["r"]), float)         # each ring's mean lag, exact at small r
            ok = r > 0
            s2.plot(k * r[ok], np.asarray(stats["iso"], float)[ok], pen=self._pen(cold, estimator), name=f"{two} {estimator}")
            chi = np.asarray(stats.get("chi", []), float)
            if not values and chi.size and np.isfinite(chi[0]) and chi[0] != 0:
                s2.plot(k * r[ok], (chi / chi[0])[ok], pen=self._pen(warm, estimator), name=f"χ/χ(0) {estimator}")
        s2.addLine(y=0.0 if values else p_phase ** 2, pen=pg.mkPen(theme.ink_muted, style=QtCore.Qt.PenStyle.DotLine))
        cuts = self.plots["cuts"]
        r = np.asarray(first["r"], float)                                   # the cuts sample integer lags along the ray
        angles = sorted(first.get("cuts", {}), key=float)
        for i, angle in enumerate(angles):
            colour = pg.mkColor(*Q_COLD)
            colour.setAlpha(255 - int(150 * i / max(len(angles), 1)))
            cuts.plot(k * r[r > 0], np.asarray(first["cuts"][angle], float)[r > 0], pen=pg.mkPen(colour, width=1.2),
                      name=f"{float(angle):g}°")
        chords = self.plots["chords"]
        for label, per_phase in sorted((res.get("chords") or {}).items(), key=lambda kv: str(kv[0])):
            colour = cold if int(label) == phase else warm
            for direction, style in (("x", QtCore.Qt.PenStyle.SolidLine), ("y", QtCore.Qt.PenStyle.DashLine)):
                d = per_phase.get(direction) or {}
                lengths = np.asarray(d.get("lengths", []), float)
                if lengths.size < 2:
                    continue
                step = float(res.get("quantum", 1.0))
                edges = np.arange(step / 2.0, lengths.max() + 1.5 * step, step)
                hist, edges = np.histogram(lengths, bins=edges, density=True)
                centres = 0.5 * (edges[1:] + edges[:-1])
                keep = hist > 0
                mean = format_length(k * float(d.get("mean", float("nan"))), unit)
                chords.plot(k * centres[keep], hist[keep] / k,              # a density per unit length
                            pen=pg.mkPen(colour, width=1.2, style=style),
                            name=f"phase {label} chords along {direction} (mean {mean})")
        lineal = res.get("lineal") or {}
        for label, per_dir in lineal.items():
            d = per_dir.get("x")
            if d is None:
                continue
            z, L = (np.asarray(d[0], float), np.asarray(d[1], float)) if isinstance(d, (tuple, list)) \
                else (np.asarray(d.get("z", []), float), np.asarray(d.get("L", []), float))
            if z.size:
                keep = (z > 0) & (L > 0)
                chords.plot(k * z[keep], L[keep], pen=pg.mkPen(ink if int(label) == phase else theme.ink_muted,
                                                           width=1.0, style=QtCore.Qt.PenStyle.DotLine),
                            name=f"phase {label} lineal path L(z)")
        c2 = self.plots["C2"]
        r = np.asarray(first.get("r_ring", first["r"]), float)             # the ring averages' own radius
        c2.plot(k * r[r > 0], np.asarray(first["iso"], float)[r > 0], pen=self._pen(cold, "aperiodic", 1.0), name=two)
        cl = res.get("C2") or {}
        if cl.get("values") is not None:
            rr = np.asarray(cl["r"], float)
            c2.plot(k * rr[rr > 0], np.asarray(cl["values"], float)[rr > 0], pen=pg.mkPen(ink, width=1.6),
                    symbol="o", symbolSize=4, symbolBrush=ink, symbolPen=None, name="C₂ (same cluster)")
        for shape, s3 in (res.get("S3") or {}).items():
            rr = np.asarray(s3["r"], float)
            c2.plot(k * rr[rr > 0], np.asarray(s3["values"], float)[rr > 0], pen=self._pen(warm, "aperiodic", 1.2),
                    symbol="t", symbolSize=4, symbolBrush=warm, symbolPen=None, name=f"{three} {shape.replace('_', ' ')}")
        self._draw_encore(res, cold, warm, ink)
        inv = {k: cl[k] for k in ("clusters", "largest_frac", "spans", "torus") if k in cl}
        text = ([f"values: mean {float(res['mean']):.4g}, σ {float(res['std']):.4g}"] if values
                else [f"phase {phase}: φ {p_phase:.3f}"])
        for estimator, stats in res["S2"].items():
            xi = stats.get("xi_e")
            if xi is not None and np.isfinite(xi):
                text.append(f"ξ(1/e) {estimator} {format_length(k * float(xi), unit)}")
        if inv:
            text.append(f"clusters {inv.get('clusters', '?')}, largest {inv.get('largest_frac', float('nan')):.1%}"
                        + ((", wraps the torus" if inv.get("torus") else ", spans the field") if inv.get("spans") else "")
                        + (" (clusters of the torus)" if inv.get("torus") else ""))
        for w in res.get("warnings") or []:
            text.append(str(w))
        self.note.setText(" · ".join(text))
