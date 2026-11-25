# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Abraham Joseph Okayli Masaryk
"""The graph view: a network a tool publishes as its result's ``graph`` entry, drawn as a graph (the
vertices at the positions the tool gives them, a sample of the edges) beside its adjacency matrix.
Reads the entry; nothing recomputes here. Lifecycle is main_window's: one window, fed at every
landing.

The entry: ``xy`` (M, 2), the vertices' positions, and ``axes``, the names of the two coordinates;
``edges`` (E, 2), the vertex pairs to draw, of the ``edge_count`` the network has; ``values``, name →
(M,), what a vertex may be coloured by; ``matrix``, the adjacency averaged over blocks of vertices
taken in ``matrix_order``; ``distance``, when the tool read the network's own distance, with its
``diameter``, ``mean_path``, ``dimension`` per ``orders`` and ``box_dimension``.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from dynamix.shell.plot_zoom import WheelAxisViewBox
from dynamix.shell.theme import current
from dynamix.shell.window_fit import TOOL_WINDOW, fit_to_screen, remember_geometry, show_while_inactive

__all__ = ["GraphWindow", "VERTICES_DRAWN"]

#: The most vertices drawn: a larger network is thinned evenly, its edges kept where both ends are drawn.
VERTICES_DRAWN = 50_000
#: The adjacency's shades, ground to ink: a drawn cell averages many pairs, and the power keeps a sparse block visible.
_SHADE_POWER = 0.4


class GraphWindow(QtWidgets.QWidget):
    """Two panels over one result's ``graph`` entry; :meth:`set_result` redraws from a new one."""

    exportRequested = QtCore.Signal()

    def __init__(self, result: dict, parent=None):
        super().__init__(parent, TOOL_WINDOW)
        show_while_inactive(self)
        self.setWindowTitle("Network graph")
        self._result: dict = {}
        self._graph: dict = {}

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        bar = QtWidgets.QHBoxLayout()
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        bar.addWidget(self.note, 1)
        bar.addWidget(QtWidgets.QLabel("Colour by"))
        self.colour_combo = QtWidgets.QComboBox()
        self.colour_combo.setToolTip("The vertex measure the vertices are coloured by, low to high")
        bar.addWidget(self.colour_combo)
        self.edges_check = QtWidgets.QCheckBox("Edges")
        self.edges_check.setToolTip("Draw the sample of the network's edges")
        self.edges_check.setChecked(True)
        bar.addWidget(self.edges_check)
        self.export_button = QtWidgets.QPushButton("Export figure…")
        self.export_button.clicked.connect(lambda _c=False: self.exportRequested.emit())
        bar.addWidget(self.export_button)
        outer.addLayout(bar)

        self._figure = pg.GraphicsLayoutWidget()
        self._figure.setBackground(current().ground)
        outer.addWidget(self._figure, 1)
        self.plots = {"graph": self._figure.addPlot(row=0, col=0, viewBox=WheelAxisViewBox()),
                      "matrix": self._figure.addPlot(row=0, col=1, viewBox=WheelAxisViewBox())}
        self.plots["matrix"].setAspectLocked(True)
        for plot in self.plots.values():
            for side in ("left", "bottom"):
                plot.getAxis(side).enableAutoSIPrefix(False)

        self.colour_combo.currentIndexChanged.connect(lambda *_a: self._draw())
        self.edges_check.toggled.connect(lambda *_a: self._draw())
        self.set_result(result)
        fit_to_screen(self, 1300, 700)
        remember_geometry(self, "graph_window")

    @property
    def _glw(self) -> QtWidgets.QWidget:
        """The widget Export figure… renders."""
        return self._figure

    def figure_record(self) -> dict:
        """What an exported figure records: the network's size, what is drawn of it, the colouring
        and, where it was read, the network's own distance."""
        g = self._graph
        distance = g.get("distance") or {}
        return {"window": "network_graph", "panels": list(self.plots), "vertices": int(len(g.get("xy", ()))),
                "edges": g.get("edge_count"), "edges_drawn": int(len(g.get("edges", ()))),
                "colour": self.colour_combo.currentData(), "axes": list(g.get("axes", ())),
                "matrix_order": g.get("matrix_order"),
                "distance": {k: (np.asarray(distance[k]).tolist() if k in ("dimension", "orders") else distance[k])
                             for k in ("diameter", "mean_path", "orders", "dimension", "box_dimension", "fit")
                             if k in distance}}

    def set_result(self, result: dict) -> None:
        self._result = result or {}
        self._graph = self._result.get("graph") or {}
        names = list(self._graph.get("values") or {})
        kept = self.colour_combo.currentData()
        self.colour_combo.blockSignals(True)
        self.colour_combo.clear()
        for name in names:
            self.colour_combo.addItem(name.replace("_", " "), name)
        if kept in names:
            self.colour_combo.setCurrentIndex(names.index(kept))
        self.colour_combo.blockSignals(False)
        self._draw()

    def _draw(self) -> None:
        theme = current()
        g = self._graph
        for plot in self.plots.values():
            plot.clear()
        if not len(g.get("xy", ())):
            self.note.setText("no network graph on the active layer")
            return
        xy = np.asarray(g["xy"], dtype=np.float64)
        edges = np.asarray(g.get("edges", np.empty((0, 2))), dtype=np.int64).reshape(-1, 2)
        step = -(-len(xy) // VERTICES_DRAWN)               # every step-th vertex of a larger network
        if step > 1:
            edges = edges[(edges % step == 0).all(axis=1)]
        graph, ink = self.plots["graph"], pg.mkColor(theme.ink)
        if self.edges_check.isChecked() and len(edges):
            ends = xy[edges.ravel()]
            graph.addItem(pg.PlotCurveItem(ends[:, 0], ends[:, 1], connect="pairs",
                                           pen=pg.mkPen(ink.red(), ink.green(), ink.blue(), 40, width=1)))
        key = self.colour_combo.currentData()
        values = np.asarray(g["values"][key], dtype=np.float64)[::step] if key else np.zeros(len(xy[::step]))
        finite = np.isfinite(values)
        lo, hi = (float(values[finite].min()), float(values[finite].max())) if finite.any() else (0.0, 1.0)
        shade = np.where(finite, (values - lo) / (hi - lo if hi > lo else 1.0), 0.0)
        brushes = [pg.mkBrush(c) for c in pg.colormap.get("viridis").getLookupTable(nPts=256)]
        muted = pg.mkBrush(theme.ink_muted)
        self.vertices = pg.ScatterPlotItem(
            xy[::step, 0], xy[::step, 1], size=5, pen=None, pxMode=True,
            brush=[brushes[int(255 * s)] if ok else muted for s, ok in zip(shade, finite)])
        graph.addItem(self.vertices)
        axes = tuple(g.get("axes") or ("", ""))
        graph.setLabel("bottom", axes[0])
        graph.setLabel("left", axes[1])
        graph.setTitle(f"coloured by {key.replace('_', ' ')}, {lo:.3g} to {hi:.3g}" if key else "")

        matrix = np.asarray(g.get("matrix", np.zeros((1, 1))), dtype=np.float64)
        top = float(matrix.max())
        image = pg.ImageItem(matrix / (top if top > 0 else 1.0), levels=(0.0, 1.0), autoDownsample=True)
        ground = np.array(pg.mkColor(theme.ground).getRgb()[:3], dtype=float)
        shades = (np.arange(256) / 255.0) ** _SHADE_POWER
        image.setLookupTable((ground + shades[:, None] * (np.array(ink.getRgb()[:3], dtype=float) - ground)).astype(np.ubyte))
        self.plots["matrix"].addItem(image)
        self.plots["matrix"].setTitle(f"adjacency, the vertices in the order of {g.get('matrix_order', 'the tool')}")

        drawn = "" if len(edges) == g.get("edge_count") else f", {len(edges):,} drawn"
        text = [f"{len(xy):,} vertices" + (f", every {step}th drawn" if step > 1 else ""),
                f"{g.get('edge_count', len(edges)):,} edges{drawn}"]
        distance = g.get("distance")
        if distance:
            zero = list(distance["orders"]).index(0)
            text += [f"diameter {distance['diameter']} edges, mean path {distance['mean_path']:.2f}",
                     f"by the network's distance D₀ {distance['dimension'][zero]:.2f}, "
                     f"box covering d_B {distance['box_dimension']:.2f}"]
        self.note.setText(" · ".join(text))
