"""The Network graph window over a result's ``graph`` entry, and its button in the main window."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6.QtWidgets")

from dynamix.model.contracts import CURVE, FIELD                    # noqa: E402
from dynamix.model.param import Param, ParamKind                    # noqa: E402


def ring(n: int = 40) -> dict:
    """A ring of n vertices on a circle, each joined to the next; a measure that runs around it."""
    a = 2 * np.pi * np.arange(n) / n
    edges = np.stack([np.arange(n), (np.arange(n) + 1) % n], axis=1)
    matrix = np.zeros((n, n), dtype=np.float32)
    matrix[edges[:, 0], edges[:, 1]] = matrix[edges[:, 1], edges[:, 0]] = 1.0
    return {"xy": np.stack([np.cos(a), np.sin(a)], axis=1).astype(np.float32), "axes": ("first", "second"),
            "edges": edges.astype(np.int32), "edge_count": n, "matrix": matrix, "matrix_order": "the ring",
            "values": {"degree": np.full(n, 2.0), "turn": np.where(np.arange(n) == 3, np.nan, a)},
            "distance": {"orders": (-2, 0, 2), "dimension": np.array([1.1, 1.0, 0.9]), "diameter": n // 2,
                         "mean_path": 10.26, "box_dimension": 0.97, "fit": (1, 10)}}


def test_the_window_draws_the_vertices_the_edges_and_the_adjacency(qtbot):
    from dynamix.shell.graph_window import GraphWindow

    window = GraphWindow({"graph": ring()})
    qtbot.addWidget(window)
    window.show()
    graph, matrix = window.plots["graph"], window.plots["matrix"]
    curve, scatter = graph.listDataItems()
    assert curve.getData()[0].size == 80 and curve.opts["connect"] == "pairs"      # two ends per edge
    assert len(scatter.points()) == 40
    assert [window.colour_combo.itemData(k) for k in range(2)] == ["degree", "turn"]
    assert graph.getAxis("bottom").labelText == "first" and "coloured by degree" in graph.titleLabel.text
    image = matrix.items[0]
    assert image.image.shape == (40, 40) and "in the order of the ring" in matrix.titleLabel.text
    note = window.note.text()
    assert note.startswith("40 vertices · 40 edges · diameter 20 edges, mean path 10.26")
    assert "D₀ 1.00" in note and "d_B 0.97" in note

    window.colour_combo.setCurrentIndex(1)                            # a vertex without a value is drawn muted
    colours = {p.brush().color().name() for p in window.vertices.points()}
    assert len(colours) > 10 and "coloured by turn" in graph.titleLabel.text
    window.edges_check.setChecked(False)
    assert len(graph.listDataItems()) == 1
    record = window.figure_record()
    assert record["window"] == "network_graph" and record["colour"] == "turn" and record["edges"] == 40
    assert record["distance"]["dimension"] == [1.1, 1.0, 0.9] and record["distance"]["diameter"] == 20

    window.set_result({"graph": {**ring(12), "values": {"turn": np.arange(12.0)}}})   # the colouring is kept by name
    assert window.colour_combo.currentData() == "turn" and len(window.vertices.points()) == 12
    window.set_result({})
    assert window.note.text() == "no network graph on the active layer" and not window.plots["graph"].listDataItems()


def test_a_network_larger_than_the_window_draws_is_thinned_with_its_edges(qtbot, monkeypatch):
    from dynamix.shell import graph_window

    monkeypatch.setattr(graph_window, "VERTICES_DRAWN", 10)
    window = graph_window.GraphWindow({"graph": ring()})
    qtbot.addWidget(window)
    assert len(window.vertices.points()) == 10 and "every 4th drawn" in window.note.text()
    drawn = [item for item in window.plots["graph"].listDataItems() if item is not window.vertices]
    assert not drawn                                                  # no edge of the ring joins two of every fourth


class NetworkTool:
    """A stand-in for a tool whose result carries a network."""

    name = "network_tool"
    label = "Network tool"
    families = ("Labs",)
    role = "primary"
    consumes = ((FIELD,),)
    produces = frozenset({CURVE})
    params = (Param("n", ParamKind.INT, default=40, min=8, max=400),)

    def compute(self, field, params: dict, *, progress=None) -> dict:
        return {"r": np.arange(8.0), "L": np.arange(8.0), "graph": ring(int(params["n"])),
                "_shape": tuple(np.shape(field.values)[:2])}

    def cache_key(self, source_id: str, params: dict) -> str:
        return f"{self.name}:{source_id}:{params['n']}"


def test_the_main_window_opens_the_graph_on_a_result_that_carries_one_and_feeds_it(qtbot, clean_registry):
    from conftest import make_field
    from dynamix.model.device import register_device
    from dynamix.shell.main_window import MainWindow

    register_device(NetworkTool())
    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win._auto_run_action.setChecked(True)
    win.show()
    win.load_field(make_field(), "mem:x")
    assert not win._graph_button.isEnabled() and not win._graph_button.isVisibleTo(win)
    win.add_device("network_tool")
    qtbot.waitUntil(lambda: win._thread is None and bool(win._active_result), timeout=60000)
    assert win._graph_button.isEnabled() and win._graph_button.isVisibleTo(win)
    win._on_graph_button_clicked()
    view = win._graph_window
    qtbot.addWidget(view)
    assert view.isVisible() and len(view.vertices.points()) == 40

    win.strips.strip(0)._on_control_changed("n", 24)
    qtbot.waitUntil(lambda: win._thread is None and win.layer.layer_id not in win._pending_layers, timeout=60000)
    assert win._graph_window is view and len(view.vertices.points()) == 24      # fed, the same window


def test_a_reopened_or_closed_graph_window_is_released(qtbot, clean_registry):
    from PySide6 import QtCore
    from shiboken6 import isValid

    from dynamix.shell.main_window import MainWindow

    win = MainWindow(steps=())
    qtbot.addWidget(win)
    win._active_result = {"graph": ring()}
    win._on_graph_button_clicked()
    first = win._graph_window
    win._on_graph_button_clicked()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert not isValid(first) and isValid(win._graph_window)

    second = win._graph_window
    second.close()
    win._refresh_recurrence_button()                                # what a landing calls
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert win._graph_window is None and not isValid(second)
